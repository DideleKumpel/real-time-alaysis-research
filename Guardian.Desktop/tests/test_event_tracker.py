from datetime import datetime

import numpy as np

from ai.types import Detection, FaceResult, FaceStatus, FrameAnalysis, Subject, compute_verdict
from app.models.incident import IncidentReason
from app.services.event_tracker import IncidentEventTracker, TrackerAction

PERSON = Detection((0, 0, 100, 200), 0.9)


def subject(status: FaceStatus | None, name: str | None = None) -> Subject:
    faces = [] if status is None else [FaceResult((10, 10, 80, 80), 0.9, status, name, 0.1)]
    return Subject(person=PERSON, faces=faces)


def frame_analysis(t: float, *subjects: Subject) -> FrameAnalysis:
    subjects = list(subjects)
    return FrameAnalysis("cam-1", t, motion=True, ai_active=True, subjects=subjects, verdict=compute_verdict(True, subjects))


def run(tracker, analyses):
    updates = [tracker.update(a, np.zeros((4, 4, 3), np.uint8)) for a in analyses]
    return [u for u in updates if u.action is not TrackerAction.NONE]


def make_tracker(known_override_ratio=None):
    return IncidentEventTracker("cam-1", grace_seconds=3, max_event_seconds=30, min_suspicious_frames=3,
                                min_unknown_frames=2, known_override_ratio=known_override_ratio,
                                clock=lambda: datetime(2026, 10, 19, 12, 0))


def test_known_person_is_not_tracked():
    tracker = make_tracker()
    assert run(tracker, [frame_analysis(t, subject(FaceStatus.KNOWN, "Anna")) for t in range(5)]) == []


def test_unknown_face_is_reported():
    tracker = make_tracker()
    analyses = [frame_analysis(t, subject(FaceStatus.UNKNOWN)) for t in range(3)] + [frame_analysis(6)]
    updates = run(tracker, analyses)
    assert [u.action for u in updates] == [TrackerAction.START, TrackerAction.FINISH]
    assert updates[-1].summary.reason is IncidentReason.UNKNOWN_FACE
    assert updates[-1].summary.snapshot is not None


def test_household_member_turning_around_is_ignored():
    tracker = make_tracker()
    analyses = [frame_analysis(t, subject(None)) for t in range(4)]                 # tyłem do kamery
    analyses += [frame_analysis(4 + t, subject(FaceStatus.KNOWN, "Anna")) for t in range(2)]
    analyses += [frame_analysis(10)]
    updates = run(tracker, analyses)
    assert updates[-1].action is TrackerAction.FINISH
    assert updates[-1].summary.reason is None


def test_stranger_without_face_next_to_household_member_is_reported():
    tracker = make_tracker()
    analyses = [frame_analysis(t, subject(FaceStatus.KNOWN, "Anna"), subject(None)) for t in range(4)]
    analyses += [frame_analysis(10)]
    summary = run(tracker, analyses)[-1].summary
    assert summary.reason is IncidentReason.NO_FACE
    assert summary.recognized_names == ["Anna"]
    assert summary.persons_count == 2


def test_single_glitch_frame_is_ignored():
    tracker = make_tracker()
    updates = run(tracker, [frame_analysis(0, subject(None)), frame_analysis(5)])
    assert updates[-1].summary.reason is None


def test_flush_finishes_active_event():
    tracker = make_tracker()
    run(tracker, [frame_analysis(t, subject(FaceStatus.UNKNOWN)) for t in range(3)])
    summary = tracker.flush()
    assert summary is not None and summary.reason is IncidentReason.UNKNOWN_FACE
    assert not tracker.active


def household_member_sometimes_misrecognized():
    """Jedna osoba: w większości klatek rozpoznana jako Anna, w 3 klatkach uznana za obcą (gorsza kamera)."""
    analyses = [frame_analysis(t, subject(FaceStatus.KNOWN, "Anna")) for t in range(6)]
    analyses[1:4] = [frame_analysis(t, subject(FaceStatus.UNKNOWN)) for t in range(1, 4)]
    return analyses + [frame_analysis(6, subject(FaceStatus.KNOWN, "Anna")), frame_analysis(20)]


def test_majority_of_known_frames_ignores_event():
    updates = run(make_tracker(known_override_ratio=1.0), household_member_sometimes_misrecognized())
    assert updates[-1].summary.reason is None


def test_strict_ratio_still_reports_mixed_event():
    updates = run(make_tracker(known_override_ratio=2.0), household_member_sometimes_misrecognized())
    assert updates[-1].summary.reason is IncidentReason.UNKNOWN_FACE


def test_override_does_not_hide_second_unidentified_person():
    analyses = [frame_analysis(t, subject(FaceStatus.KNOWN, "Anna"), subject(FaceStatus.UNKNOWN)) for t in range(4)]
    updates = run(make_tracker(known_override_ratio=0.25), analyses + [frame_analysis(10)])
    assert updates[-1].summary.reason is IncidentReason.UNKNOWN_FACE
