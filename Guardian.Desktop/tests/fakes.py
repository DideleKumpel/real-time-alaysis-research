"""Zastępniki modeli AI do testów logiki (bez ładowania YOLO i DeepFace)."""

import numpy as np

from ai.types import Detection


class FakeDetector:
    """Zawsze jedna „głowa” w lewym górnym rogu (albo żadna, gdy `heads=False`)."""

    is_loaded = True

    def __init__(self, heads: bool = True):
        self.heads = heads

    def detect(self, frame):
        return [], [Detection((10, 10, 110, 110), 0.9)] if self.heads else []


class FakeEmbedder:
    """Embedding = średnia jasność kanałów — warianty (rozmycie, przyciemnienie) dają różne wektory."""

    is_loaded = True

    def __init__(self, model_name="Facenet"):
        self.model_name = model_name

    def embed(self, image):
        return image.reshape(-1, 3).mean(axis=0).astype(np.float32) + 1
