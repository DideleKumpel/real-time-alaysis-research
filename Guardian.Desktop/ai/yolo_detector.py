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


def is_night_frame(frame: np.ndarray, max_brightness: float = 60.0, max_color: float = 1.5) -> bool:
    """Czy klatka wygląda na nocną: kamera w trybie IR (obraz prawie bez koloru) albo bardzo ciemno.

    Liczone na co 8. pikselu, więc koszt jest pomijalny względem YOLO.
    `max_color` — średnia różnica między kanałami (0-255); obraz IR / czarno-biały ma ją bliską zera.
    """
    if frame is None or frame.size == 0:
        return False
    sample = frame[::8, ::8].astype(np.float32)
    if sample.ndim == 2 or sample.shape[2] == 1:
        return True
    b, g, r = sample[..., 0], sample[..., 1], sample[..., 2]
    brightness = float((0.114 * b + 0.587 * g + 0.299 * r).mean())
    color = float((np.abs(r - g) + np.abs(g - b)).mean() / 2.0)
    return color <= max_color or brightness <= max_brightness


class YoloDetector:
    """Detekcja osób i głów modelem YOLO (dataset Person&Head).

    Jedna instancja jest współdzielona przez wątki wszystkich kamer, dlatego
    wywołanie modelu jest chronione blokadą (wspólną z FaceEmbedder — patrz bootstrap).

    Opcjonalny model nocny (`night_model_path`, np. YOLO po fine-tuningu na obrazach nocnych)
    jest używany dla klatek, które `is_night_frame` uzna za nocne; bez niego każda klatka idzie
    do modelu dziennego.
    """

    def __init__(
        self,
        model_path: str,
        person_class_id: int = 0,
        head_class_id: int = 1,
        confidence: float = 0.45,
        lock: threading.Lock | None = None,
        night_model_path: str | None = None,
        night_max_brightness: float = 60.0,
        night_max_color: float = 1.5,
    ):
        self.model_path = model_path
        self.person_class_id = person_class_id
        self.head_class_id = head_class_id
        self.confidence = confidence
        self.model = None
        self.night_model_path = night_model_path or None
        self.night_model = None
        self.night_person_class_id = person_class_id
        self.night_head_class_id = head_class_id
        self.night_max_brightness = night_max_brightness
        self.night_max_color = night_max_color
        self.last_mode = "day"          # który model obsłużył ostatnią klatkę ("day" / "night")
        self._lock = lock or threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self):
        if self.model is None:
            self._swap(self.model_path)
        if self.night_model_path and self.night_model is None:
            self._swap_night(self.night_model_path)
        return self.model

    def set_night_model(self, model_path: str | None) -> None:
        """Ustawia (albo wyłącza, gdy None/"") model nocny; obecny zostaje, jeśli nowy jest niepoprawny."""
        model_path = model_path or None
        if model_path is not None and model_path == self.night_model_path and self.night_model is not None:
            return
        if model_path is None:
            with self._lock:
                self.night_model, self.night_model_path = None, None
            logger.info("Model YOLO (noc): taki sam jak w dzień")
            return
        if self.model is None:
            self.night_model_path = model_path
            return
        self._swap_night(model_path)
        logger.info("Model YOLO (noc): %s", model_path)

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

    def _swap_night(self, model_path: str) -> None:
        from ultralytics import YOLO

        model = YOLO(model_path)
        person_id, head_id = resolve_class_ids(model.names, self.person_class_id, self.head_class_id)
        with self._lock:
            model(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)  # rozgrzewka
            self.night_model, self.night_model_path = model, model_path
            self.night_person_class_id, self.night_head_class_id = person_id, head_id

    def is_night(self, frame: np.ndarray) -> bool:
        return is_night_frame(frame, self.night_max_brightness, self.night_max_color)

    def detect(self, frame: np.ndarray) -> tuple[list[Detection], list[Detection]]:
        """Zwraca (osoby, głowy) posortowane malejąco po polu ramki."""
        if self.model is None:
            raise RuntimeError("Model YOLO nie został załadowany.")

        night = self.night_model is not None and self.is_night(frame)
        with self._lock:
            if night and self.night_model is not None:
                model, person_id, head_id = self.night_model, self.night_person_class_id, self.night_head_class_id
            else:
                model, person_id, head_id = self.model, self.person_class_id, self.head_class_id
                night = False
            result = model(frame, conf=self.confidence, verbose=False)[0]
        self.last_mode = "night" if night else "day"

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
