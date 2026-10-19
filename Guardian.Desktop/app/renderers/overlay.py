"""Rysowanie wyników analizy AI na kopii klatki (podgląd na żywo i miniatury incydentów)."""

import cv2
import numpy as np

from ai.types import FaceStatus, FrameAnalysis

FACE_COLORS = {
    FaceStatus.KNOWN: (0, 200, 0),
    FaceStatus.UNKNOWN: (0, 0, 230),
    FaceStatus.UNREADABLE: (0, 165, 255),
}
PERSON_COLOR = (200, 160, 60)
REC_COLOR = (0, 0, 255)


def _label(img: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    x, y = origin
    y = max(y, 16)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y + 2), color, -1)
    cv2.putText(img, text, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)


def _face_label(status: FaceStatus, name: str | None, distance: float | None) -> str:
    # cv2.putText nie obsługuje polskich znaków — etykiety bez diakrytyków
    if status is FaceStatus.KNOWN:
        return f"{name} ({distance:.2f})" if distance is not None else str(name)
    if status is FaceStatus.UNKNOWN:
        return "OBCY" if distance is None else f"OBCY ({distance:.2f})"
    return "TWARZ NIECZYTELNA"


def draw_analysis(frame: np.ndarray, analysis: FrameAnalysis | None, recording: bool = False) -> np.ndarray:
    output = frame.copy()

    if analysis is not None:
        for subject in analysis.subjects:
            if subject.person is not None:
                x1, y1, x2, y2 = subject.person.box
                color = FACE_COLORS[subject.status] if subject.faces else FACE_COLORS[FaceStatus.UNREADABLE]
                cv2.rectangle(output, (x1, y1), (x2, y2), PERSON_COLOR, 1)
                if not subject.faces:
                    _label(output, "OSOBA (BRAK TWARZY)", (x1, y1 - 4), color)

            for face in subject.faces:
                x1, y1, x2, y2 = face.box
                color = FACE_COLORS[face.status]
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
                _label(output, _face_label(face.status, face.name, face.distance), (x1, y1 - 4), color)

    if recording:
        cv2.circle(output, (24, 24), 9, REC_COLOR, -1)
        cv2.putText(output, "REC", (40, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.7, REC_COLOR, 2, cv2.LINE_AA)

    return output
