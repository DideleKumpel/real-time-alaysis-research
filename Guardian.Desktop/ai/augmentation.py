"""Warianty zdjęcia twarzy symulujące słabsze kamery (augmentacja przy rejestracji twarzy).

Każdy wariant daje osobny embedding, więc obraz z rozmytej / słabej kamery ma w bazie
bliższy odpowiednik niż tylko ostre zdjęcie referencyjne.
"""

from __future__ import annotations

import cv2
import numpy as np

ORIGINAL = "original"


def _blur(image: np.ndarray, kernel: int) -> np.ndarray:
    return cv2.GaussianBlur(image, (kernel, kernel), 0)


def _low_resolution(image: np.ndarray, target: int = 40) -> np.ndarray:
    height, width = image.shape[:2]
    scale = target / max(height, width)
    if scale >= 1:
        return image.copy()
    small = cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def _jpeg(image: np.ndarray, quality: int = 25) -> np.ndarray:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR) if ok else image.copy()


def _gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    table = ((np.arange(256) / 255.0) ** gamma * 255).astype(np.uint8)
    return cv2.LUT(image, table)


def _noise(image: np.ndarray, sigma: float = 12.0) -> np.ndarray:
    rng = np.random.default_rng(0)  # deterministycznie — te same warianty przy ponownym przeliczeniu
    noisy = image.astype(np.float32) + rng.normal(0, sigma, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


AUGMENTATIONS = {
    "blur": lambda img: _blur(img, 5),
    "blur_strong": lambda img: _blur(img, 11),
    "low_res": _low_resolution,
    "jpeg": _jpeg,
    "dark": lambda img: _gamma(img, 1.8),
    "noise": _noise,
}

VARIANT_LABELS = {
    ORIGINAL: "oryginał",
    "blur": "lekkie rozmycie",
    "blur_strong": "silne rozmycie",
    "low_res": "niska rozdzielczość",
    "jpeg": "mocna kompresja",
    "dark": "przyciemnienie",
    "noise": "szum",
}


def generate_variants(face_bgr: np.ndarray, augment: bool = True) -> list[tuple[str, np.ndarray]]:
    variants = [(ORIGINAL, face_bgr)]
    if augment:
        variants += [(name, transform(face_bgr)) for name, transform in AUGMENTATIONS.items()]
    return variants
