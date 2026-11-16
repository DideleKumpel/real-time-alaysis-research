"""Symulacja nocnej pracy kamery na klatkach dziennych.

Model degradacji (kolejność jak w torze kamery):
  1. spadek oświetlenia: skalowanie jasności + krzywa gamma (ciemne partie giną najbardziej),
  2. tryb nocny/IR: obraz monochromatyczny (kamery z doświetlaniem IR przechodzą w czerń-biel),
  3. szum sensora: Poisson (szum śrutowy przy małej liczbie fotonów) + gaussowski szum odczytu,
  3b. automatyczne wzmocnienie (AGC): kamera podbija sygnał do zadanej jasności, wzmacniając też szum,
  4. lekkie rozmycie (dłuższy czas naświetlania / ruch, słabsza ostrość w nocy),
  5. kompresja JPEG (strumień z kamery przy niskim bitrate).

Wszystko jest deterministyczne dla danego ziarna (seed), więc powtórzenia różnią się
realizacją szumu, a wynik da się odtworzyć.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class NightParams:
    brightness: float = 0.20        # mnożnik jasności (0..1) — ilość światła względem dnia
    gamma: float = 1.3              # >1 przyciemnia cienie mocniej niż światła
    grayscale: bool = True          # tryb IR
    photon_scale: float = 60.0      # „liczba fotonów” na poziom jasności 1.0 — mniejsza = więcej szumu Poissona
    read_noise_sigma: float = 2.0   # szum odczytu (w skali 0-255, przed wzmocnieniem)
    agc_target_mean: float = 0.30   # docelowa średnia jasność po wzmocnieniu (0..1)
    agc_max_gain: float = 4.0       # maksymalne wzmocnienie
    blur_kernel: int = 3            # rozmiar jądra Gaussa (0 = brak)
    jpeg_quality: int = 45

    def as_dict(self) -> dict:
        return asdict(self)


DEFAULT_NIGHT = NightParams()


def simulate_night(image_bgr: np.ndarray, seed: int, params: NightParams = DEFAULT_NIGHT) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = image_bgr.astype(np.float32) / 255.0

    # 1. mniej światła
    img = np.clip(img * params.brightness, 0.0, 1.0) ** params.gamma

    # 2. tryb IR (monochromatyczny)
    if params.grayscale:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = np.repeat(gray[:, :, None], 3, axis=2)

    # 3. szum: Poisson (zależny od sygnału) + gauss (odczyt)
    photons = rng.poisson(img * params.photon_scale).astype(np.float32) / params.photon_scale
    img = photons + rng.normal(0.0, params.read_noise_sigma / 255.0, img.shape).astype(np.float32)
    if params.grayscale:  # szum w IR jest taki sam we wszystkich kanałach
        img = np.repeat(img[:, :, :1], 3, axis=2)

    # 3b. AGC — wzmocnienie sygnału razem z szumem
    mean = float(np.clip(img, 0, 1).mean())
    if mean > 1e-6:
        img = img * min(params.agc_max_gain, params.agc_target_mean / mean)

    out = np.clip(img * 255.0, 0, 255).astype(np.uint8)

    # 4. rozmycie
    if params.blur_kernel and params.blur_kernel > 1:
        k = params.blur_kernel | 1
        out = cv2.GaussianBlur(out, (k, k), 0)

    # 5. kompresja
    ok, encoded = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, params.jpeg_quality])
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR) if ok else out


def frame_seed(run_seed: int, sequence: str, frame_number: int) -> int:
    """Stabilne ziarno dla klatki (niezależne od kolejności przetwarzania i od modelu YOLO)."""
    h = 0
    for ch in sequence:
        h = (h * 131 + ord(ch)) % 1_000_003
    return (run_seed * 1_000_003 + h) * 100_000 + frame_number


if __name__ == "__main__":
    # Podgląd: python night.py <ścieżka_do_klatki> [wyjście.jpg]
    import sys
    from pathlib import Path

    from chokepoint import read_image

    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_name(src.stem + "_night.jpg")
    day = read_image(src)
    night = simulate_night(day, seed=0)
    side = np.hstack([day, night])
    ok, enc = cv2.imencode(".jpg", side)
    enc.tofile(str(dst))
    print(f"Zapisano porównanie dzień | noc: {dst}")
