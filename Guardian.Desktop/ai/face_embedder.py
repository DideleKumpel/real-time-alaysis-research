from __future__ import annotations

import threading

import numpy as np

from core.logger import get_logger

logger = get_logger(__name__)


class FaceEmbedder:
    """Wyznaczanie embeddingu twarzy modelem DeepFace (w aplikacji: SFace).

    DeepFace importowany jest leniwie w `load()`, bo import TensorFlow trwa kilka sekund.
    Nazwa modelu jest zapisywana przy embeddingach w bazie (embeddingi różnych modeli są nieporównywalne).
    """

    def __init__(self, model_name: str = "SFace", detector_backend: str = "skip", lock: threading.Lock | None = None):
        self.model_name = model_name
        self.detector_backend = detector_backend
        self._deepface = None
        self._lock = lock or threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._deepface is not None

    def load(self) -> None:
        if self._deepface is not None:
            return
        from deepface import DeepFace

        self._deepface = DeepFace
        with self._lock:  # rozgrzewka; przy pierwszym użyciu DeepFace pobiera wagi
            self._deepface.represent(
                img_path=np.zeros((160, 160, 3), dtype=np.uint8),
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=False,
            )

    def embed(self, face_bgr: np.ndarray) -> np.ndarray | None:
        if self._deepface is None:
            raise RuntimeError("Model DeepFace nie został załadowany.")

        try:
            with self._lock:
                results = self._deepface.represent(
                    img_path=face_bgr,
                    model_name=self.model_name,
                    detector_backend=self.detector_backend,
                    enforce_detection=False,
                    align=True,
                )
        except Exception as exc:
            logger.warning("DeepFace: błąd wyznaczania embeddingu: %s", exc)
            return None

        if not results:
            return None
        return np.asarray(results[0]["embedding"], dtype=np.float32)
