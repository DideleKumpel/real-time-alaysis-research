from __future__ import annotations

import threading

import numpy as np

from ai.types import Detection
from core.logger import get_logger

logger = get_logger(__name__)


def resolve_class_ids(names: dict[int, str], person_fallback: int = 0, head_fallback: int = 1) -> tuple[int, int]:
    """Znajduje ID klas "osoba" i "głowa" po nazwach (np. 'Person', 'Human head')."""
    lowered = {class_id: str(name).lower() for class_id, name in names.items()}
    head = next((cid for cid, name in lowered.items() if "head" in name), None)
    person = next((cid for cid, name in lowered.items() if ("person" in name or "human" in name) and cid != head), None)
    if head is None or person is None:
        if len(names) == 2 and {person_fallback, head_fallback} == set(names):
            return person_fallback, head_fallback
        raise ValueError(f"Model nie zawiera klas osoby i głowy (klasy: {list(names.values())}).")
    return person, head


class YoloDetector:
    """Detekcja osób i głów modelem YOLO (dataset Person&Head).

    Jedna instancja jest współdzielona przez wątki wszystkich kamer, dlatego
    wywołanie modelu jest chronione blokadą (wspólną z FaceEmbedder — patrz bootstrap).
    """

    def __init__(
        self,
        model_path: str,
        person_class_id: int = 0,
        head_class_id: int = 1,
        confidence: float = 0.45,
        lock: threading.Lock | None = None,
    ):
        self.model_path = model_path
        self.person_class_id = person_class_id
        self.head_class_id = head_class_id
        self.confidence = confidence
        self.model = None
        self._lock = lock or threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self):
        if self.model is None:
            self._swap(self.model_path)
        return self.model

    def set_model(self, model_path: str) -> None:
        """Ładuje inny model; obecny zostaje, jeśli nowy jest niepoprawny."""
        if model_path == self.model_path and self.model is not None:
            return
        if self.model is None:
            self.model_path = model_path
            return
        self._swap(model_path)
        logger.info("Model YOLO: %s", model_path)

    def _swap(self, model_path: str) -> None:
        from ultralytics import YOLO

        model = YOLO(model_path)
        person_id, head_id = resolve_class_ids(model.names, self.person_class_id, self.head_class_id)
        with self._lock:
            model(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)  # rozgrzewka
            self.model, self.model_path = model, model_path
            self.person_class_id, self.head_class_id = person_id, head_id

    def detect(self, frame: np.ndarray) -> tuple[list[Detection], list[Detection]]:
        """Zwraca (osoby, głowy) posortowane malejąco po polu ramki."""
        if self.model is None:
            raise RuntimeError("Model YOLO nie został załadowany.")

        with self._lock:
            result = self.model(frame, conf=self.confidence, verbose=False)[0]
            person_id, head_id = self.person_class_id, self.head_class_id

        persons: list[Detection] = []
        heads: list[Detection] = []
        for box in result.boxes:
            class_id = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detection = Detection((x1, y1, x2, y2), float(box.conf[0]))
            if class_id == person_id:
                persons.append(detection)
            elif class_id == head_id:
                heads.append(detection)

        persons.sort(key=lambda d: d.area, reverse=True)
        heads.sort(key=lambda d: d.area, reverse=True)
        return persons, heads
