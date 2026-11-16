"""Warunki oświetlenia dla testów scenariuszowych (run_scenarios.py).

ChokePoint jest nagrany w budynku (korytarze, bramki wejściowe), więc „wnętrze” to oryginalne
klatki. Warunki zewnętrzne są SYMULOWANE na tych samych klatkach — tak jak noc w `night.py`:

  sun        pełne słońce: prześwietlenie, wysoki kontrast, ciepła barwa, przepalone jasne partie,
  backlight  pod słońce: jasne tło od góry (niebo), kamera dobiera ekspozycję do tła,
             więc twarz jest ciemna; poświata obiektywu obniża kontrast,
  overcast   pochmurno: rozproszone, płaskie światło, niski kontrast, chłodna barwa,
  dusk       zmierzch: mało światła, chłodna barwa, szum + automatyczne wzmocnienie (AGC),
  night      noc z doświetlaczem IR — dokładnie `night.simulate_night` z głównego benchmarku.

Klucz „day” oznacza oryginalną klatkę (zgodnie z run_benchmark.py). Wszystko jest
deterministyczne dla ziarna klatki, więc wynik da się odtworzyć.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from night import DEFAULT_NIGHT, simulate_night


@dataclass(frozen=True)
class LightParams:
    exposure: float = 1.0                       # mnożnik jasności (ilość światła × ekspozycja kamery)
    gamma: float = 1.0                          # >1 przyciemnia cienie, <1 je rozjaśnia
    contrast: float = 1.0                       # wokół średniej jasności
    saturation: float = 1.0
    tint_bgr: tuple[float, float, float] = (1.0, 1.0, 1.0)   # balans bieli (B, G, R)
    glare: float = 0.0                          # jasność poświaty od góry kadru (niebo / słońce za osobą)
    glare_height: float = 0.55                  # jaka część wysokości kadru jest objęta poświatą
    veil: float = 0.0                           # równomierna mgiełka (odblask w obiektywie), obniża kontrast
    photon_scale: float = 0.0                   # >0 = szum Poissona (mniejsza wartość = więcej szumu)
    read_noise_sigma: float = 0.0               # szum odczytu (skala 0-255)
    agc_target_mean: float = 0.0                # >0 = automatyczne wzmocnienie do tej średniej jasności
    agc_max_gain: float = 1.0
    blur_kernel: int = 0
    jpeg_quality: int = 90

    def as_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, LightParams] = {
    "sun": LightParams(exposure=1.55, gamma=0.85, contrast=1.25, saturation=1.15,
                       tint_bgr=(0.90, 1.0, 1.08), jpeg_quality=80),
    "backlight": LightParams(exposure=0.50, gamma=1.10, contrast=0.85, glare=0.70, glare_height=0.60,
                             veil=0.10, jpeg_quality=75),
    "overcast": LightParams(exposure=0.80, gamma=1.0, contrast=0.75, saturation=0.75,
                            tint_bgr=(1.06, 1.0, 0.94), photon_scale=400.0, read_noise_sigma=1.0,
                            jpeg_quality=75),
    "dusk": LightParams(exposure=0.30, gamma=1.15, contrast=0.95, saturation=0.6, tint_bgr=(1.15, 1.0, 0.85),
                        photon_scale=120.0, read_noise_sigma=1.5, agc_target_mean=0.33, agc_max_gain=3.0,
                        blur_kernel=3, jpeg_quality=60),
}

CONDITION_LABELS: dict[str, str] = {
    "day": "wnętrze (oryginał)",
    "sun": "zewnątrz: pełne słońce (symulacja)",
    "backlight": "zewnątrz: pod słońce (symulacja)",
    "overcast": "zewnątrz: pochmurno (symulacja)",
    "dusk": "zewnątrz: zmierzch (symulacja)",
    "night": "noc IR (symulacja)",
}
ALL_CONDITIONS = tuple(CONDITION_LABELS)
LIGHT_CONDITIONS = ALL_CONDITIONS          # test „oświetlenie” używa wszystkich


def simulate_light(image_bgr: np.ndarray, seed: int, p: LightParams) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = image_bgr.astype(np.float32) / 255.0

    # 1. ekspozycja + gamma
    img = np.clip(img * p.exposure, 0.0, 1.0) ** p.gamma

    # 2. kontrast i nasycenie
    if p.contrast != 1.0:
        mean = float(img.mean())
        img = (img - mean) * p.contrast + mean
    if p.saturation != 1.0:
        gray = cv2.cvtColor(np.clip(img, 0, 1), cv2.COLOR_BGR2GRAY)[:, :, None]
        img = gray + (img - gray) * p.saturation
    img = img * np.asarray(p.tint_bgr, dtype=np.float32)[None, None, :]

    # 3. poświata od góry (niebo / słońce za osobą) i mgiełka obiektywu: dodaje światło, zjada kontrast
    if p.glare > 0:
        h = img.shape[0]
        ramp = np.clip(1.0 - np.arange(h, dtype=np.float32) / max(1.0, p.glare_height * h), 0.0, 1.0) ** 1.5
        img = img + p.glare * ramp[:, None, None]
    if p.veil > 0:
        img = img * (1.0 - p.veil) + p.veil
    img = np.clip(img, 0.0, 1.0)

    # 4. szum sensora
    if p.photon_scale > 0:
        img = rng.poisson(img * p.photon_scale).astype(np.float32) / p.photon_scale
    if p.read_noise_sigma > 0:
        img = img + rng.normal(0.0, p.read_noise_sigma / 255.0, img.shape).astype(np.float32)

    # 5. AGC — podbija sygnał razem z szumem
    if p.agc_target_mean > 0:
        mean = float(np.clip(img, 0, 1).mean())
        if mean > 1e-6:
            img = img * min(p.agc_max_gain, max(1.0, p.agc_target_mean / mean))

    out = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    if p.blur_kernel and p.blur_kernel > 1:
        k = p.blur_kernel | 1
        out = cv2.GaussianBlur(out, (k, k), 0)
    ok, encoded = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, p.jpeg_quality])
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR) if ok else out


def apply_condition(condition: str, image_bgr: np.ndarray, seed: int) -> np.ndarray:
    """Zwraca klatkę w danych warunkach. „day” = oryginał, „night” = night.py, reszta = PRESETS."""
    if condition == "day":
        return image_bgr
    if condition == "night":
        return simulate_night(image_bgr, seed, DEFAULT_NIGHT)
    if condition in PRESETS:
        return simulate_light(image_bgr, seed, PRESETS[condition])
    raise KeyError(f"Nieznane warunki: {condition}. Dostępne: {', '.join(ALL_CONDITIONS)}")


def all_params() -> dict:
    return {"night": DEFAULT_NIGHT.as_dict(), **{k: v.as_dict() for k, v in PRESETS.items()}}


if __name__ == "__main__":
    # Podgląd wszystkich warunków: python lighting.py <klatka.jpg> [wyjście.jpg]
    import sys
    from pathlib import Path

    from chokepoint import read_image

    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_name(src.stem + "_warunki.jpg")
    base = read_image(src)
    tiles = []
    for cond in ALL_CONDITIONS:
        tile = apply_condition(cond, base, seed=0).copy()
        cv2.putText(tile, cond, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(tile, cond, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(base))
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    ok, enc = cv2.imencode(".jpg", grid)
    enc.tofile(str(dst))
    print(f"Zapisano podgląd warunków: {dst}")
