from __future__ import annotations

import threading
import time
from typing import Callable, Mapping

import numpy as np

from ai.face_embedder import FaceEmbedder
from ai.face_matcher import FaceMatcher
from ai.motion_detector import MotionDetector
from ai.types import Detection, FaceResult, FaceStatus, FrameAnalysis, Verdict, compute_verdict, crop_box, group_subjects
from ai.yolo_detector import YoloDetector

KnownFacesProvider = Callable[[], Mapping[str, np.ndarray]]


class _CameraState:
    def __init__(self, motion_detector: MotionDetector):
        self.motion_detector = motion_detector
        self.last_motion = float("-inf")
        self.last_presence = float("-inf")


class MonitoringPipeline:
    """Analiza klatki: ruch → YOLO (osoby i głowy) → rozpoznanie twarzy → werdykt.

    Pipeline niczego nie nagrywa i nie tworzy incydentów — zwraca `FrameAnalysis`,
    a decyzję o zdarzeniu podejmuje warstwa aplikacji (`IncidentEventTracker`).
    Stan (detektor ruchu) jest trzymany osobno dla każdej kamery.
    """

    def __init__(
        self,
        detector: YoloDetector,
        embedder: FaceEmbedder,
        matcher: FaceMatcher,
        known_faces_provider: KnownFacesProvider,
        *,
        min_face_size: int = 60,
        face_margin: int = 10,
        max_faces_per_frame: int = 5,
        ai_hold_seconds: float = 3.0,
        motion_detector_factory: Callable[[], MotionDetector] = MotionDetector,
    ):
        self.detector = detector
        self.embedder = embedder
        self.matcher = matcher
        self.known_faces_provider = known_faces_provider
        self.min_face_size = min_face_size
        self.face_margin = face_margin
        self.max_faces_per_frame = max_faces_per_frame
        self.ai_hold_seconds = ai_hold_seconds
        self.motion_detector_factory = motion_detector_factory
        self._camera_states: dict[str, _CameraState] = {}
        self._states_lock = threading.Lock()

    def initialize(self) -> None:
        self.detector.load()
        self.embedder.load()

    @property
    def is_ready(self) -> bool:
        return self.detector.is_loaded and self.embedder.is_loaded

    def reset_camera(self, camera_id: str) -> None:
        with self._states_lock:
            self._camera_states.pop(camera_id, None)

    def _state(self, camera_id: str) -> _CameraState:
        with self._states_lock:
            state = self._camera_states.get(camera_id)
            if state is None:
                state = _CameraState(self.motion_detector_factory())
                self._camera_states[camera_id] = state
            return state

    def analyze(self, frame: np.ndarray, camera_id: str, timestamp: float | None = None) -> FrameAnalysis:
        now = time.monotonic() if timestamp is None else timestamp
        state = self._state(camera_id)

        motion, _ = state.motion_detector.detect(frame)
        if motion:
            state.last_motion = now

        # YOLO działa przy ruchu oraz chwilę po nim — i dopóki widać osobę (np. stoi nieruchomo).
        recent_activity = max(state.last_motion, state.last_presence)
        ai_active = (now - recent_activity) <= self.ai_hold_seconds
        if not ai_active:
            return FrameAnalysis(camera_id, now, motion, ai_active=False, verdict=Verdict.IDLE)

        persons, heads = self.detector.detect(frame)
        faces = self._recognize_faces(frame, heads)
        subjects = group_subjects(persons, faces)
        if subjects:
            state.last_presence = now

        return FrameAnalysis(
            camera_id=camera_id,
            timestamp=now,
            motion=motion,
            ai_active=True,
            subjects=subjects,
            verdict=compute_verdict(motion, subjects),
        )

    def _recognize_faces(self, frame: np.ndarray, heads: list[Detection]) -> list[FaceResult]:
        if not heads:
            return []

        known_faces = self.known_faces_provider()
        results: list[FaceResult] = []
        for index, head in enumerate(heads):
            if index >= self.max_faces_per_frame:
                results.append(FaceResult(head.box, head.confidence, FaceStatus.UNREADABLE))
                continue

            crop = crop_box(frame, head.box, self.face_margin)
            if crop.size == 0 or min(crop.shape[:2]) < self.min_face_size:
                results.append(FaceResult(head.box, head.confidence, FaceStatus.UNREADABLE))
                continue

            embedding = self.embedder.embed(crop)
            if embedding is None:
                results.append(FaceResult(head.box, head.confidence, FaceStatus.UNREADABLE))
                continue

            name, distance = self.matcher.match(embedding, known_faces)
            status = FaceStatus.KNOWN if name is not None else FaceStatus.UNKNOWN
            results.append(FaceResult(head.box, head.confidence, status, name, distance))

        return results
