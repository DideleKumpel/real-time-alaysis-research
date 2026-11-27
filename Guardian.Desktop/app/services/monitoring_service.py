from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ai.pipeline import MonitoringPipeline
from ai.types import FrameAnalysis
from app.config.sensitivity import get_profile
from app.models.app_settings import AiSettings
from app.models.camera import Camera
from app.services.alert_service import AlertService
from app.services.camera_service import CameraService
from app.services.clip_recorder import ClipRecorder
from app.services.event_tracker import EventSummary, IncidentEventTracker, TrackerAction
from app.services.face_service import FaceService
from app.services.incident_service import IncidentService
from app.services.settings_service import SettingsService
from core.logger import get_logger

logger = get_logger(__name__)

_CAPTURE_OPEN_LOCK = threading.Lock()
# Na Windows kamery USB otwieramy jawnie przez Media Foundation — domyślnie OpenCV przy
# nieistniejącym indeksie próbuje kolejnych backendów (DSHOW, obsensor), co bywa niestabilne.
_INDEX_BACKEND = cv2.CAP_MSMF if sys.platform.startswith("win") else cv2.CAP_ANY
MAX_RECONNECT_SECONDS = 60.0


class CameraStatus(str, Enum):
    CONNECTING = "connecting"
    ONLINE = "online"
    OFFLINE = "offline"

    @property
    def label(self) -> str:
        return {"connecting": "Łączenie…", "online": "Online", "offline": "Offline"}[self.value]


class MonitoringState(str, Enum):
    STOPPED = "stopped"
    LOADING = "loading"
    RUNNING = "running"
    ERROR = "error"


@dataclass(frozen=True)
class MonitoringConfig:
    recordings_dir: Path
    capture_width: int = 1280
    capture_height: int = 720
    reconnect_seconds: float = 5.0
    analysis_max_fps: float = 10.0
    pre_event_seconds: float = 3.0
    fallback_fps: float = 15.0
    grace_seconds: float = 3.0
    max_event_seconds: float = 30.0
    min_suspicious_frames: int = 8
    min_unknown_frames: int = 5
    known_override_ratio: float | None = 1.0


@dataclass(frozen=True)
class CameraSnapshot:
    camera_id: str
    status: CameraStatus
    frame: np.ndarray | None
    analysis: FrameAnalysis | None
    recording: bool
    fps: float


EventFinishedCallback = Callable[[Camera, EventSummary, Path | None], None]


class CameraWorker:
    """Obsługa jednej kamery w dwóch wątkach.

    - wątek przechwytywania czyta klatki w tempie kamery i karmi nimi rejestrator,
      więc nagranie ma prawdziwy FPS niezależnie od szybkości AI,
    - wątek analizy bierze najnowszą klatkę, uruchamia pipeline i steruje zdarzeniem.
    UI nie wykonuje żadnej analizy — odczytuje tylko `snapshot()`.
    """

    def __init__(
        self,
        camera: Camera,
        pipeline: MonitoringPipeline,
        config: MonitoringConfig,
        on_event_finished: EventFinishedCallback,
    ):
        self.camera = camera
        self.pipeline = pipeline
        self.config = config
        self.on_event_finished = on_event_finished
        self.recorder = ClipRecorder(config.recordings_dir, config.pre_event_seconds, config.fallback_fps)
        self.tracker = IncidentEventTracker(
            camera.id,
            grace_seconds=config.grace_seconds,
            max_event_seconds=config.max_event_seconds,
            min_suspicious_frames=config.min_suspicious_frames,
            min_unknown_frames=config.min_unknown_frames,
            known_override_ratio=config.known_override_ratio,
        )

        self._stop = threading.Event()
        self._frame_ready = threading.Condition()
        self._frame: np.ndarray | None = None
        self._frame_seq = 0
        self._analysis: FrameAnalysis | None = None
        self._status = CameraStatus.CONNECTING

        self._capture_thread = threading.Thread(target=self._capture_loop, name=f"capture-{camera.id}", daemon=True)
        self._analysis_thread = threading.Thread(target=self._analysis_loop, name=f"analysis-{camera.id}", daemon=True)

    def start(self) -> None:
        self._capture_thread.start()
        self._analysis_thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        with self._frame_ready:
            self._frame_ready.notify_all()
        self._analysis_thread.join(timeout)
        self._capture_thread.join(timeout)
        self._finish_event(self.tracker.flush())
        self.recorder.close()
        self.pipeline.reset_camera(self.camera.id)
        logger.info("Zatrzymano kamerę %s", self.camera.id)

    @property
    def status(self) -> CameraStatus:
        return self._status

    def snapshot(self) -> CameraSnapshot:
        return CameraSnapshot(
            camera_id=self.camera.id,
            status=self._status,
            frame=self._frame,
            analysis=self._analysis,
            recording=self.recorder.is_recording,
            fps=self.recorder.measured_fps,
        )

    def _open_capture(self) -> cv2.VideoCapture | None:
        # Otwieranie kamer jest serializowane: równoległe otwieranie kilku urządzeń (zwłaszcza
        # nieistniejącego indeksu, gdy OpenCV przeszukuje kolejne backendy) wywracało proces na Windows.
        with _CAPTURE_OPEN_LOCK:
            try:
                if self.camera.source_type == "index":
                    capture = cv2.VideoCapture(self.camera.capture_source, _INDEX_BACKEND)
                else:
                    capture = cv2.VideoCapture(self.camera.capture_source)
            except Exception as exc:
                logger.warning("Kamera %s: błąd otwarcia źródła: %s", self.camera.id, exc)
                return None

            if not capture.isOpened():
                capture.release()
                return None

            if self.camera.source_type == "index":
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.capture_width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.capture_height)
            return capture

    def _capture_loop(self) -> None:
        retry_delay = self.config.reconnect_seconds
        while not self._stop.is_set():
            self._status = CameraStatus.CONNECTING
            capture = self._open_capture()
            if capture is None:
                self._status = CameraStatus.OFFLINE
                logger.warning("Kamera %s (%s) niedostępna, ponowna próba za %.0fs",
                               self.camera.id, self.camera.source, retry_delay)
                self._stop.wait(retry_delay)
                retry_delay = min(retry_delay * 2, MAX_RECONNECT_SECONDS)
                continue

            retry_delay = self.config.reconnect_seconds
            self._status = CameraStatus.ONLINE
            logger.info("Kamera %s połączona (źródło %s)", self.camera.id, self.camera.source)
            failures = 0
            while not self._stop.is_set():
                ok, frame = capture.read()
                if not ok or frame is None:
                    failures += 1
                    if failures >= 30:
                        break
                    self._stop.wait(0.05)
                    continue

                failures = 0
                self.recorder.push(frame, time.monotonic())
                with self._frame_ready:
                    self._frame = frame
                    self._frame_seq += 1
                    self._frame_ready.notify_all()

            with _CAPTURE_OPEN_LOCK:
                capture.release()
            self._status = CameraStatus.OFFLINE
            if not self._stop.is_set():
                logger.warning("Kamera %s utraciła połączenie", self.camera.id)
                self._stop.wait(self.config.reconnect_seconds)

    def _analysis_loop(self) -> None:
        last_seq = 0
        min_interval = 1.0 / self.config.analysis_max_fps

        while not self._stop.is_set():
            with self._frame_ready:
                self._frame_ready.wait_for(lambda: self._stop.is_set() or self._frame_seq != last_seq, timeout=1.0)
                if self._stop.is_set():
                    break
                has_new_frame = self._frame_seq != last_seq
                frame, last_seq = self._frame, self._frame_seq

            if not has_new_frame or frame is None:
                # brak klatek (kamera offline) — trwające zdarzenie i tak musi się zakończyć
                self._finish_event(self.tracker.check_timeout(time.monotonic()))
                continue

            started = time.monotonic()
            try:
                analysis = self.pipeline.analyze(frame, self.camera.id, started)
                update = self.tracker.update(analysis, frame)
            except Exception:
                logger.exception("Kamera %s: błąd analizy klatki", self.camera.id)
                self._stop.wait(1.0)
                continue

            self._analysis = analysis
            if update.action is TrackerAction.START:
                stem = f"{self.camera.id}_{datetime.now():%Y%m%d_%H%M%S}"
                self.recorder.start(stem)
                logger.info("Kamera %s: początek zdarzenia (%s)", self.camera.id, analysis.verdict.value)
            elif update.action is TrackerAction.FINISH:
                self._finish_event(update.summary)

            elapsed = time.monotonic() - started
            if elapsed < min_interval:
                self._stop.wait(min_interval - elapsed)

    def _finish_event(self, summary: EventSummary | None) -> None:
        if summary is None:
            return

        video_path = self.recorder.stop(keep=summary.should_report)
        if not summary.should_report:
            logger.info("Kamera %s: zdarzenie zignorowane (rozpoznani: %s, podejrzane klatki: %d)",
                        self.camera.id, summary.recognized_names or "-", summary.suspicious_frames)
            return

        try:
            self.on_event_finished(self.camera, summary, video_path)
        except Exception:
            logger.exception("Kamera %s: nie udało się zapisać incydentu", self.camera.id)


class MonitoringService:
    """Uruchamia monitoring wszystkich kamer w tle — niezależnie od otwartego widoku UI.

    Odpowiada też za zastosowanie ustawień AI (czułość, modele) do działającego systemu.
    """

    def __init__(
        self,
        pipeline: MonitoringPipeline,
        camera_service: CameraService,
        incident_service: IncidentService,
        alert_service: AlertService,
        face_service: FaceService,
        settings_service: SettingsService,
        config: MonitoringConfig,
        on_incident: Callable[[], None] | None = None,
    ):
        self.pipeline = pipeline
        self.on_incident = on_incident  # np. natychmiastowa wysyłka do API
        self.camera_service = camera_service
        self.incident_service = incident_service
        self.alert_service = alert_service
        self.face_service = face_service
        self.settings_service = settings_service
        self.config = config
        self.state = MonitoringState.STOPPED
        self.status_message = ""
        self.error: str | None = None
        self._workers: dict[str, CameraWorker] = {}
        self._lock = threading.Lock()
        self._apply_lock = threading.Lock()

    def start(self) -> None:
        """Ładuje modele AI w tle (kilka–kilkanaście sekund) i startuje kamery."""
        if self.state in (MonitoringState.LOADING, MonitoringState.RUNNING):
            return
        self.state = MonitoringState.LOADING
        threading.Thread(target=self._load_and_run, name="monitoring-loader", daemon=True).start()

    def _load_and_run(self) -> None:
        try:
            self.status_message = "Ładowanie modeli AI…"
            logger.info("Ładowanie modeli AI…")
            self.pipeline.initialize()
            self.status_message = "Przygotowanie bazy twarzy…"
            self.face_service.ensure_embeddings()
        except Exception as exc:
            logger.exception("Nie udało się załadować modeli AI")
            self.error = str(exc)
            self.state = MonitoringState.ERROR
            return

        self._apply_runtime(self.settings_service.current)
        logger.info("Modele AI gotowe")
        self.status_message = ""
        self.state = MonitoringState.RUNNING
        self.sync_cameras()

    # --- ustawienia AI -------------------------------------------------------------

    def _apply_runtime(self, settings: AiSettings) -> None:
        """Parametry zależne od czułości; detektory ruchu i trackery biorą je przy restarcie kamer."""
        profile = get_profile(settings.sensitivity)
        self.pipeline.detector.confidence = profile.yolo_confidence
        self.pipeline.matcher.similarity_threshold = self.settings_service.face_threshold(settings)
        self.face_service.use_augmentation = settings.augmentation
        self.config = replace(
            self.config,
            min_suspicious_frames=profile.min_suspicious_frames,
            min_unknown_frames=profile.min_unknown_frames,
            known_override_ratio=profile.known_override_ratio,
        )

    def apply_settings(self, new: AiSettings) -> None:
        """Zapisuje i stosuje ustawienia (blokujące — wołać z wątku w tle).

        Zmiana modelu YOLO: zatrzymanie kamer → załadowanie modelu → restart kamer.
        Jeśli nowego modelu nie da się załadować, przywracane są poprzednie ustawienia.
        """
        with self._apply_lock:
            old = self.settings_service.current
            detector = self.pipeline.detector

            if not self.pipeline.is_ready:
                # modele nie są załadowane — wystarczy zapisać, zostaną użyte przy starcie
                if self.state is MonitoringState.LOADING:
                    raise RuntimeError("Modele AI jeszcze się ładują — spróbuj za chwilę.")
                detector.model_path = self.settings_service.yolo_model_path(new)
                detector.night_model_path = self.settings_service.night_yolo_model_path(new)
                self.settings_service.save(new)
                return

            self.state = MonitoringState.LOADING
            self._stop_workers()
            applied: AiSettings | None = None
            try:
                if new.yolo_model != old.yolo_model:
                    self.status_message = "Ładowanie modelu YOLO…"
                    detector.set_model(self.settings_service.yolo_model_path(new))
                if self.settings_service.night_yolo_model_path(new) != self.settings_service.night_yolo_model_path(old):
                    self.status_message = "Ładowanie nocnego modelu YOLO…"
                    detector.set_night_model(self.settings_service.night_yolo_model_path(new))
                self.settings_service.save(new)
                applied = new
            except Exception:
                logger.exception("Nie udało się zastosować ustawień — przywracam poprzednie")
                try:
                    detector.set_model(self.settings_service.yolo_model_path(old))
                    detector.set_night_model(self.settings_service.night_yolo_model_path(old))
                except Exception:
                    logger.exception("Nie udało się przywrócić poprzednich modeli")
            finally:
                self._apply_runtime(applied or old)
                self.face_service.invalidate_cache()
                self.status_message = ""
                self.state = MonitoringState.RUNNING
                self.sync_cameras()

            if applied is None:
                raise RuntimeError("Nie udało się załadować wybranego modelu — przywrócono poprzednie ustawienia.")

    # --- kamery ------------------------------------------------------------------

    def sync_cameras(self) -> None:
        """Dopasowuje uruchomione wątki do aktualnej listy kamer."""
        if self.state is not MonitoringState.RUNNING:
            return

        cameras = {camera.id: camera for camera in self.camera_service.list_cameras()}
        to_stop: list[CameraWorker] = []
        with self._lock:
            for camera_id, worker in list(self._workers.items()):
                if camera_id not in cameras or cameras[camera_id] != worker.camera:
                    to_stop.append(self._workers.pop(camera_id))

            for camera_id, camera in cameras.items():
                if camera_id not in self._workers:
                    worker = CameraWorker(camera, self.pipeline, self.config, self._on_event_finished)
                    self._workers[camera_id] = worker
                    worker.start()
                    logger.info("Uruchomiono monitoring kamery %s", camera_id)

        for worker in to_stop:
            threading.Thread(target=worker.stop, name=f"stop-{worker.camera.id}", daemon=True).start()

    def snapshot(self, camera_id: str) -> CameraSnapshot | None:
        with self._lock:
            worker = self._workers.get(camera_id)
        return worker.snapshot() if worker else None

    def latest_frame(self, camera_id: str) -> np.ndarray | None:
        snapshot = self.snapshot(camera_id)
        return snapshot.frame if snapshot else None

    def camera_status(self, camera_id: str) -> CameraStatus | None:
        with self._lock:
            worker = self._workers.get(camera_id)
        return worker.status if worker else None

    def _stop_workers(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for worker in workers:
            worker.stop()

    def stop(self) -> None:
        self._stop_workers()
        if self.state is MonitoringState.RUNNING:
            self.state = MonitoringState.STOPPED

    def _on_event_finished(self, camera: Camera, summary: EventSummary, video_path: Path | None) -> None:
        incident = self.incident_service.create_from_event(camera, summary, video_path)
        self.alert_service.publish(incident)
        if self.on_incident is not None:
            self.on_incident()
