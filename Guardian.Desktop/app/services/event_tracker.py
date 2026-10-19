from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Callable

import numpy as np

from ai.types import FaceStatus, FrameAnalysis, Verdict
from app.models.incident import IncidentReason


@dataclass
class EventSummary:
    camera_id: str
    started_at: datetime
    ended_at: datetime
    reason: IncidentReason | None  # None = zdarzenie do zignorowania
    persons_count: int
    recognized_names: list[str]
    suspicious_frames: int
    unknown_frames: int
    known_frames: int = 0
    snapshot: np.ndarray | None = field(default=None, repr=False)
    snapshot_analysis: FrameAnalysis | None = field(default=None, repr=False)

    @property
    def should_report(self) -> bool:
        return self.reason is not None


class TrackerAction(str, Enum):
    NONE = "none"
    START = "start"    # rozpocznij nagrywanie
    FINISH = "finish"  # zakończ nagrywanie, decyzja w `summary.reason`


@dataclass
class TrackerUpdate:
    action: TrackerAction
    summary: EventSummary | None = None


class IncidentEventTracker:
    """Łączy kolejne wyniki analizy klatek jednej kamery w zdarzenie i decyduje, czy je zgłosić.

    - Zdarzenie zaczyna się od pierwszej podejrzanej klatki (obca twarz lub osoba bez twarzy).
    - Kończy się, gdy przez `grace_seconds` nikogo nie widać, albo po `max_event_seconds`.
    - Jeśli wszystkie widoczne osoby zostały choć raz rozpoznane jako domownicy, a klatek "domownik"
      jest >= `known_override_ratio` * klatek "obcy", zdarzenie jest ignorowane — ta sama osoba bywa
      chwilami błędnie uznana za obcą (gorsza kamera, kąt). `known_override_ratio=None` wyłącza tę regułę.
    - Zgłaszane jako "obca osoba", gdy obca twarz wystąpiła w >= `min_unknown_frames` klatkach.
    - W przeciwnym razie ignorowane, jeśli wszystkie widoczne osoby rozpoznano jako domowników
      (np. domownik wszedł tyłem i dopiero potem pokazał twarz).
    - Osoba bez rozpoznanej twarzy jest zgłaszana, gdy była widoczna w >= `min_suspicious_frames` klatkach.
    """

    def __init__(
        self,
        camera_id: str,
        *,
        grace_seconds: float = 3.0,
        max_event_seconds: float = 30.0,
        min_suspicious_frames: int = 3,
        min_unknown_frames: int = 2,
        known_override_ratio: float | None = 1.0,
        clock: Callable[[], datetime] = datetime.now,
    ):
        self.camera_id = camera_id
        self.grace_seconds = grace_seconds
        self.max_event_seconds = max_event_seconds
        self.min_suspicious_frames = min_suspicious_frames
        self.min_unknown_frames = min_unknown_frames
        self.known_override_ratio = known_override_ratio
        self._clock = clock
        self._active = False
        self._reset()

    @property
    def active(self) -> bool:
        return self._active

    def _reset(self) -> None:
        self._started = 0.0
        self._started_at: datetime | None = None
        self._last_presence = 0.0
        self._suspicious_frames = 0
        self._unknown_frames = 0
        self._known_frames = 0
        self._max_subjects = 0
        self._max_known = 0
        self._names: set[str] = set()
        self._snapshot: np.ndarray | None = None
        self._snapshot_analysis: FrameAnalysis | None = None
        self._snapshot_score: tuple[int, int] = (-1, -1)

    def update(self, analysis: FrameAnalysis, frame: np.ndarray | None = None) -> TrackerUpdate:
        if not self._active:
            if not analysis.is_suspicious:
                return TrackerUpdate(TrackerAction.NONE)
            self._active = True
            self._started = analysis.timestamp
            self._started_at = self._clock()
            self._last_presence = analysis.timestamp
            self._accumulate(analysis, frame)
            return TrackerUpdate(TrackerAction.START)

        self._accumulate(analysis, frame)
        summary = self.check_timeout(analysis.timestamp)
        if summary is not None:
            return TrackerUpdate(TrackerAction.FINISH, summary)
        return TrackerUpdate(TrackerAction.NONE)

    def check_timeout(self, now: float) -> EventSummary | None:
        """Kończy zdarzenie, jeśli minął czas karencji lub maksymalny czas trwania."""
        if not self._active:
            return None
        if now - self._last_presence >= self.grace_seconds or now - self._started >= self.max_event_seconds:
            return self._finish()
        return None

    def flush(self) -> EventSummary | None:
        """Wymusza zakończenie trwającego zdarzenia (np. przy zatrzymaniu kamery)."""
        return self._finish() if self._active else None

    def _accumulate(self, analysis: FrameAnalysis, frame: np.ndarray | None) -> None:
        if not analysis.subjects:
            return

        self._last_presence = analysis.timestamp
        known = [subject for subject in analysis.subjects if subject.status is FaceStatus.KNOWN]
        self._max_subjects = max(self._max_subjects, len(analysis.subjects))
        self._max_known = max(self._max_known, len(known))
        self._names.update(subject.known_name for subject in known if subject.known_name)

        if known:
            self._known_frames += 1
        if analysis.verdict is Verdict.UNKNOWN:
            self._unknown_frames += 1
        if analysis.is_suspicious:
            self._suspicious_frames += 1

        if frame is not None:
            severity = 2 if analysis.verdict is Verdict.UNKNOWN else int(analysis.is_suspicious)
            largest = max(subject.person.area if subject.person else 0 for subject in analysis.subjects)
            score = (severity, largest)
            if score > self._snapshot_score:
                self._snapshot_score = score
                self._snapshot = frame
                self._snapshot_analysis = analysis

    def _decide_reason(self) -> IncidentReason | None:
        all_identified = bool(self._names) and self._max_subjects <= self._max_known
        if (
            all_identified
            and self.known_override_ratio is not None
            and self._known_frames >= self.known_override_ratio * self._unknown_frames
        ):
            return None
        if self._unknown_frames >= self.min_unknown_frames:
            return IncidentReason.UNKNOWN_FACE
        if all_identified:
            return None
        if self._suspicious_frames >= self.min_suspicious_frames:
            return IncidentReason.UNKNOWN_FACE if self._unknown_frames else IncidentReason.NO_FACE
        return None

    def _finish(self) -> EventSummary:
        summary = EventSummary(
            camera_id=self.camera_id,
            started_at=self._started_at or self._clock(),
            ended_at=self._clock(),
            reason=self._decide_reason(),
            persons_count=self._max_subjects,
            recognized_names=sorted(self._names),
            suspicious_frames=self._suspicious_frames,
            unknown_frames=self._unknown_frames,
            known_frames=self._known_frames,
            snapshot=self._snapshot,
            snapshot_analysis=self._snapshot_analysis,
        )
        self._active = False
        self._reset()
        return summary
