"""Wczytywanie zbioru ChokePoint: sekwencje, ground truth (pozycje oczu), przejścia osób.

Oczekiwany układ (po rozpakowaniu archiwów z https://arma.sourceforge.net/chokepoint/):

    datasets/ChokePoint/
        groundtruth/P1E_S1_C1.xml ...        (pliki XML mogą leżeć w dowolnym podfolderze)
        P1E_S1/P1E_S1_C1/00000000.jpg ...

Format XML (jedna klatka = <frame number="...">, osoba = element z atrybutem id,
oczy = elementy leftEye/rightEye z atrybutami x, y). Parser jest tolerancyjny na nazwy tagów.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# P2E ma dwa nagrania tej samej kamery: P2E_S1_C1.1 i P2E_S1_C1.2 (osobne foldery i pliki XML)
SEQUENCE_RE = re.compile(r"^(P\d)([EL])_(S\d)_(C\d)(?:\.\d)?$")


@dataclass(frozen=True)
class FaceGT:
    person_id: str
    left_eye: tuple[float, float] | None
    right_eye: tuple[float, float] | None

    @property
    def eye_center(self) -> tuple[float, float] | None:
        eyes = [e for e in (self.left_eye, self.right_eye) if e is not None]
        if not eyes:
            return None
        return float(np.mean([e[0] for e in eyes])), float(np.mean([e[1] for e in eyes]))

    @property
    def eye_distance(self) -> float:
        if self.left_eye is None or self.right_eye is None:
            return 0.0
        return float(np.hypot(self.left_eye[0] - self.right_eye[0], self.left_eye[1] - self.right_eye[1]))


@dataclass
class Sequence:
    name: str                       # np. P1E_S2_C1 albo P2E_S2_C1.1
    portal: str
    direction: str                  # E = wejście, L = wyjście
    session: str                    # S1..S5
    camera: str                     # C1..C3
    frames_dir: Path
    frame_files: dict[int, Path]    # numer klatki -> plik
    gt: dict[int, list[FaceGT]]     # numer klatki -> osoby z oczami

    @property
    def background_frames(self) -> list[int]:
        """Pierwsze 100 klatek każdej sekwencji jest puste (modelowanie tła wg autorów zbioru)."""
        return [n for n in sorted(self.frame_files) if n < 100 and n not in self.gt]


@dataclass
class PersonPass:
    """Jedno przejście osoby przez bramkę widziane przez jedną kamerę (= jedno „zdarzenie”)."""

    sequence: str
    person_id: str
    frames: list[int] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.sequence}#{self.person_id}#{self.frames[0]}"


def _parse_point(element: ET.Element | None) -> tuple[float, float] | None:
    if element is None:
        return None
    try:
        return float(element.attrib["x"]), float(element.attrib["y"])
    except (KeyError, ValueError):
        return None


def parse_groundtruth(xml_path: Path) -> dict[int, list[FaceGT]]:
    tree = ET.parse(xml_path)
    result: dict[int, list[FaceGT]] = {}
    for frame in tree.getroot().iter():
        if frame.tag.lower() != "frame":
            continue
        number = frame.attrib.get("number") or frame.attrib.get("id")
        if number is None:
            continue
        faces = []
        for person in frame:
            person_id = person.attrib.get("id")
            if person_id is None:
                continue
            left = right = None
            for child in person:
                tag = child.tag.lower()
                if "left" in tag:
                    left = _parse_point(child)
                elif "right" in tag:
                    right = _parse_point(child)
            if left is not None or right is not None:
                faces.append(FaceGT(person_id.strip(), left, right))
        if faces:
            result[int(number)] = faces
    return result


def _frame_number(path: Path) -> int | None:
    stem = path.stem
    return int(stem) if stem.isdigit() else None


def discover(dataset_dir: Path) -> tuple[dict[str, Sequence], list[str]]:
    """Zwraca (sekwencje z ground truth, ostrzeżenia)."""
    warnings: list[str] = []
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Brak folderu zbioru: {dataset_dir}")

    xml_files = {p.stem: p for p in dataset_dir.rglob("*.xml") if SEQUENCE_RE.match(p.stem)}
    frame_dirs = {p.name: p for p in dataset_dir.rglob("*") if p.is_dir() and SEQUENCE_RE.match(p.name)}

    sequences: dict[str, Sequence] = {}
    for name, frames_dir in sorted(frame_dirs.items()):
        files = {}
        for f in frames_dir.iterdir():
            if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                n = _frame_number(f)
                if n is not None:
                    files[n] = f
        if not files:
            warnings.append(f"{name}: brak klatek .jpg")
            continue
        if name not in xml_files:
            warnings.append(f"{name}: brak pliku ground truth {name}.xml — sekwencja pominięta")
            continue
        portal, direction, session, camera = SEQUENCE_RE.match(name).groups()
        gt = parse_groundtruth(xml_files[name])
        if not gt:
            warnings.append(f"{name}: ground truth bez osób — sprawdź format XML")
            continue
        missing = sum(1 for n in gt if n not in files)
        if missing:
            warnings.append(f"{name}: {missing} klatek z ground truth nie ma na dysku")
        sequences[name] = Sequence(name, portal, direction, session, camera, frames_dir, files, gt)

    for name in xml_files:
        if name not in frame_dirs:
            warnings.append(f"{name}: jest ground truth, ale brak folderu z klatkami (nie pobrano tej sesji?)")
    return sequences, warnings


def build_passes(seq: Sequence, gap_frames: int) -> list[PersonPass]:
    """Dzieli klatki z ground truth na przejścia: ta sama osoba, przerwy <= gap_frames."""
    passes: list[PersonPass] = []
    open_passes: dict[str, PersonPass] = {}
    for n in sorted(seq.gt):
        if n not in seq.frame_files:
            continue
        for face in seq.gt[n]:
            current = open_passes.get(face.person_id)
            if current is None or n - current.frames[-1] > gap_frames:
                current = PersonPass(seq.name, face.person_id, [])
                passes.append(current)
                open_passes[face.person_id] = current
            current.frames.append(n)
    return passes


def read_image(path: Path) -> np.ndarray:
    """cv2.imread nie obsługuje ścieżek z polskimi znakami na Windows — czytamy przez numpy."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Nie można odczytać obrazu: {path}")
    return image
