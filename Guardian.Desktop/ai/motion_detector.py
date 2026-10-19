import cv2
import numpy as np


class MotionDetector:
    """Detekcja ruchu metodą różnicy kolejnych klatek (na pomniejszonym obrazie).

    Próg jest względny (udział zmienionych pikseli), więc nie zależy od rozdzielczości kamery.
    """

    def __init__(self, diff_threshold: int = 25, min_area_ratio: float = 0.002, work_width: int = 320):
        self.diff_threshold = diff_threshold
        self.min_area_ratio = min_area_ratio
        self.work_width = work_width
        self._previous_gray = None
        self._kernel = np.ones((3, 3), dtype=np.uint8)

    def detect(self, frame: np.ndarray) -> tuple[bool, np.ndarray]:
        height, width = frame.shape[:2]
        if width > self.work_width:
            scale = self.work_width / width
            frame = cv2.resize(frame, (self.work_width, max(1, int(height * scale))), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)

        if self._previous_gray is None or self._previous_gray.shape != gray.shape:
            self._previous_gray = gray
            return False, np.zeros_like(gray)

        diff = cv2.absdiff(self._previous_gray, gray)
        self._previous_gray = gray

        _, mask = cv2.threshold(diff, self.diff_threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)

        changed_ratio = cv2.countNonZero(mask) / mask.size
        return changed_ratio >= self.min_area_ratio, mask

    def reset(self) -> None:
        self._previous_gray = None
