"""Typy wyników zwracanych przez warstwę AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

Box = tuple[int, int, int, int]  # x1, y1, x2, y2


def box_area(box: Box) -> int:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def box_center(box: Box) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def box_contains_point(box: Box, point: tuple[float, float]) -> bool:
    x1, y1, x2, y2 = box
    px, py = point
    return x1 <= px <= x2 and y1 <= py <= y2


def crop_box(frame, box: Box, margin: int = 0):
    """Wycina fragment klatki z marginesem, przycięty do granic obrazu."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    return frame[max(0, y1 - margin):min(height, y2 + margin), max(0, x1 - margin):min(width, x2 + margin)]


class FaceStatus(str, Enum):
    KNOWN = "known"            # dopasowano do znanej osoby
    UNKNOWN = "unknown"        # czytelna twarz, ale obca
    UNREADABLE = "unreadable"  # za mała / błąd embeddingu / brak twarzy


class Verdict(str, Enum):
    IDLE = "idle"        # brak ruchu, YOLO wstrzymane
    MOTION = "motion"    # ruch, ale nie wykryto osób
    KNOWN = "known"      # wszystkie widoczne osoby rozpoznane jako domownicy
    UNKNOWN = "unknown"  # co najmniej jedna obca twarz
    NO_FACE = "no_face"  # osoba, której twarzy nie da się rozpoznać


@dataclass(frozen=True)
class Detection:
    box: Box
    confidence: float

    @property
    def area(self) -> int:
        return box_area(self.box)


@dataclass(frozen=True)
class FaceResult:
    box: Box
    confidence: float
    status: FaceStatus
    name: str | None = None
    distance: float | None = None


@dataclass
class Subject:
    """Jedna osoba na klatce: sylwetka (jeśli wykryta) i należące do niej głowy."""

    person: Detection | None
    faces: list[FaceResult] = field(default_factory=list)

    @property
    def box(self) -> Box:
        if self.person is not None:
            return self.person.box
        return self.faces[0].box

    @property
    def status(self) -> FaceStatus:
        statuses = {face.status for face in self.faces}
        if FaceStatus.UNKNOWN in statuses:
            return FaceStatus.UNKNOWN
        if FaceStatus.KNOWN in statuses:
            return FaceStatus.KNOWN
        return FaceStatus.UNREADABLE

    @property
    def known_name(self) -> str | None:
        for face in self.faces:
            if face.status is FaceStatus.KNOWN:
                return face.name
        return None


@dataclass
class FrameAnalysis:
    camera_id: str
    timestamp: float
    motion: bool
    ai_active: bool
    subjects: list[Subject] = field(default_factory=list)
    verdict: Verdict = Verdict.IDLE

    @property
    def is_suspicious(self) -> bool:
        return self.verdict in (Verdict.UNKNOWN, Verdict.NO_FACE)

    @property
    def faces(self) -> list[FaceResult]:
        return [face for subject in self.subjects for face in subject.faces]


def group_subjects(persons: list[Detection], faces: list[FaceResult]) -> list[Subject]:
    """Przypisuje głowy do sylwetek (środek głowy w ramce osoby).

    Głowa pasująca do kilku sylwetek trafia do najmniejszej z nich, a głowa bez
    sylwetki tworzy osobny obiekt (np. osoba widoczna tylko od ramion w górę).
    """
    subjects = [Subject(person=person) for person in persons]
    by_area = sorted(subjects, key=lambda subject: subject.person.area)
    orphans: list[Subject] = []

    for face in faces:
        center = box_center(face.box)
        owner = next((s for s in by_area if box_contains_point(s.person.box, center)), None)
        if owner is None:
            orphans.append(Subject(person=None, faces=[face]))
        else:
            owner.faces.append(face)

    return subjects + orphans


def compute_verdict(motion: bool, subjects: list[Subject]) -> Verdict:
    if not subjects:
        return Verdict.MOTION if motion else Verdict.IDLE

    statuses = {subject.status for subject in subjects}
    if FaceStatus.UNKNOWN in statuses:
        return Verdict.UNKNOWN
    if FaceStatus.UNREADABLE in statuses:
        return Verdict.NO_FACE
    return Verdict.KNOWN
