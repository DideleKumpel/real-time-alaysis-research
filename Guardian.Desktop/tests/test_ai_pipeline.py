"""Testy logiki pipeline'u na atrapach YOLO/DeepFace (bez ładowania modeli)."""

import numpy as np
import pytest

from ai.face_matcher import FaceMatcher
from ai.pipeline import MonitoringPipeline
from ai.types import Detection, FaceResult, FaceStatus, Verdict, compute_verdict, group_subjects

ANNA = np.array([1.0, 0.0, 0.0], dtype=np.float32)
STRANGER = np.array([0.0, 1.0, 0.0], dtype=np.float32)


class FakeDetector:
    is_loaded = True

    def __init__(self):
        self.persons: list[Detection] = []
        self.heads: list[Detection] = []
        self.calls = 0

    def load(self):
        pass

    def detect(self, frame):
        self.calls += 1
        return list(self.persons), list(self.heads)


class FakeEmbedder:
    """Zwraca embedding zależny od pozycji głowy: lewa połowa klatki = Anna, prawa = obcy."""

    is_loaded = True

    def load(self):
        pass

    def embed(self, crop):
        return ANNA if crop.mean() < 128 else STRANGER


class FakeMotion:
    def __init__(self):
        self.motion = True

    def detect(self, frame):
        return self.motion, None


@pytest.fixture
def setup():
    detector = FakeDetector()
    motion = FakeMotion()
    pipeline = MonitoringPipeline(
        detector,
        FakeEmbedder(),
        FaceMatcher(0.4),
        lambda: {"Anna": ANNA[None, :]},
        min_face_size=60,
        face_margin=0,
        ai_hold_seconds=3.0,
        motion_detector_factory=lambda: motion,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:, 320:] = 255  # prawa połowa jasna → "obcy"
    return pipeline, detector, motion, frame


def test_matcher_known_and_unknown():
    matcher = FaceMatcher(0.4)
    assert matcher.match(ANNA, {"Anna": ANNA[None, :]})[0] == "Anna"
    assert matcher.match(STRANGER, {"Anna": ANNA[None, :]})[0] is None
    assert matcher.match(ANNA, {}) == (None, None)


def test_no_motion_skips_yolo(setup):
    pipeline, detector, motion, frame = setup
    motion.motion = False
    result = pipeline.analyze(frame, "cam", timestamp=0.0)
    assert result.verdict is Verdict.IDLE
    assert detector.calls == 0


def test_known_face(setup):
    pipeline, detector, _, frame = setup
    detector.persons = [Detection((0, 0, 300, 480), 0.9)]
    detector.heads = [Detection((50, 20, 150, 120), 0.9)]
    result = pipeline.analyze(frame, "cam", timestamp=0.0)
    assert result.verdict is Verdict.KNOWN
    assert result.subjects[0].known_name == "Anna"


def test_unknown_face_not_hidden_by_larger_known_face(setup):
    pipeline, detector, _, frame = setup
    detector.heads = [
        Detection((50, 20, 250, 220), 0.9),   # duża, znana
        Detection((400, 20, 480, 100), 0.9),  # mniejsza, obca
    ]
    result = pipeline.analyze(frame, "cam", timestamp=0.0)
    assert result.verdict is Verdict.UNKNOWN


def test_person_without_face_is_no_face(setup):
    pipeline, detector, _, frame = setup
    detector.persons = [Detection((0, 0, 300, 480), 0.9)]
    result = pipeline.analyze(frame, "cam", timestamp=0.0)
    assert result.verdict is Verdict.NO_FACE


def test_too_small_face_is_unreadable(setup):
    pipeline, detector, _, frame = setup
    detector.heads = [Detection((50, 20, 80, 50), 0.9)]
    result = pipeline.analyze(frame, "cam", timestamp=0.0)
    assert result.faces[0].status is FaceStatus.UNREADABLE
    assert result.verdict is Verdict.NO_FACE


def test_yolo_keeps_running_while_person_stands_still(setup):
    pipeline, detector, motion, frame = setup
    detector.persons = [Detection((0, 0, 300, 480), 0.9)]
    pipeline.analyze(frame, "cam", timestamp=0.0)
    motion.motion = False
    result = pipeline.analyze(frame, "cam", timestamp=10.0)  # brak ruchu, ale osoba była widziana
    assert result.ai_active is False  # po 10 s bez ruchu i obecności AI się wyłącza
    pipeline.analyze(frame, "cam", timestamp=10.0)
    motion.motion = True
    pipeline.analyze(frame, "cam", timestamp=11.0)
    motion.motion = False
    result = pipeline.analyze(frame, "cam", timestamp=13.0)
    assert result.ai_active and result.verdict is Verdict.NO_FACE


def test_group_subjects_assigns_heads_to_persons():
    persons = [Detection((0, 0, 200, 400), 0.9)]
    faces = [
        FaceResult((50, 10, 120, 80), 0.9, FaceStatus.KNOWN, "Anna", 0.1),
        FaceResult((400, 10, 470, 80), 0.9, FaceStatus.UNREADABLE),
    ]
    subjects = group_subjects(persons, faces)
    assert len(subjects) == 2
    assert subjects[0].known_name == "Anna"
    assert subjects[1].person is None
    assert compute_verdict(True, subjects) is Verdict.NO_FACE
