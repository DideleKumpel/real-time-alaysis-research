"""Składanie zależności aplikacji (jedyne miejsce, które zna konkretne implementacje).

W etapie API wystarczy tu podmienić repozytoria SQLite/JSON na klientów API
oraz AlertService na wersję wysyłającą incydenty na serwer.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from ai.face_embedder import FaceEmbedder
from ai.face_matcher import FaceMatcher
from ai.motion_detector import MotionDetector
from ai.pipeline import MonitoringPipeline
from ai.yolo_detector import YoloDetector
from app.config import settings
from app.repositories.camera_repository import JsonCameraRepository
from app.repositories.database import Database
from app.repositories.face_repository import SqliteFaceRepository
from app.repositories.incident_repository import SqliteIncidentRepository
from app.repositories.settings_repository import JsonSettingsRepository
from app.repositories.user_repository import SqliteUserRepository
from app.services.alert_service import AlertService
from app.services.auth_service import AuthService
from app.services.camera_service import CameraService
from app.services.face_service import FaceService
from app.services.incident_service import IncidentService
from app.services.monitoring_service import MonitoringConfig, MonitoringService
from app.services.settings_service import SettingsService
from app.services.user_service import UserService
from core.logger import configure_logging, get_logger

logger = get_logger(__name__)


@dataclass
class AppContext:
    database: Database
    auth_service: AuthService
    user_service: UserService
    camera_service: CameraService
    face_service: FaceService
    incident_service: IncidentService
    alert_service: AlertService
    settings_service: SettingsService
    monitoring_service: MonitoringService

    def shutdown(self) -> None:
        self.monitoring_service.stop()
        self.database.close()


def bootstrap_application() -> AppContext:
    """Tworzy serwisy. Modele AI ładuje dopiero `monitoring_service.start()` (w tle)."""
    configure_logging(settings.LOGS_DIR)

    database = Database(settings.DATABASE_PATH)
    user_repository = SqliteUserRepository(database)
    settings_service = SettingsService(JsonSettingsRepository(settings.APP_SETTINGS_PATH))
    ai_settings = settings_service.current
    profile = settings_service.profile

    # Jedna blokada dla YOLO (PyTorch) i DeepFace (TensorFlow): równoległe wywołania obu
    # bibliotek z różnych wątków kamer powodowały crash procesu (access violation) na Windows.
    inference_lock = threading.Lock()
    detector = YoloDetector(
        settings_service.yolo_model_path(),
        person_class_id=settings.YOLO_PERSON_CLASS_ID,
        head_class_id=settings.YOLO_HEAD_CLASS_ID,
        confidence=profile.yolo_confidence,
        lock=inference_lock,
    )
    embedder = FaceEmbedder(ai_settings.face_model, settings.DEEPFACE_BACKEND, lock=inference_lock)

    face_service = FaceService(
        SqliteFaceRepository(database),
        detector,
        embedder,
        settings.FACES_DIR,
        min_face_size=settings.MIN_FACE_SIZE,
        face_margin=settings.FACE_CROP_MARGIN,
        use_augmentation=ai_settings.augmentation,
    )
    _import_legacy_faces(face_service)

    pipeline = MonitoringPipeline(
        detector,
        embedder,
        FaceMatcher(settings_service.face_threshold()),
        face_service.known_faces,
        min_face_size=settings.MIN_FACE_SIZE,
        face_margin=settings.FACE_CROP_MARGIN,
        max_faces_per_frame=settings.MAX_FACES_PER_FRAME,
        ai_hold_seconds=settings.AI_HOLD_SECONDS,
        # fabryka czyta bieżący profil czułości — nowe detektory ruchu powstają przy restarcie kamer
        motion_detector_factory=lambda: MotionDetector(
            settings.MOTION_DIFF_THRESHOLD, settings_service.profile.motion_min_area_ratio
        ),
    )

    auth_service = AuthService(user_repository)
    camera_service = CameraService(JsonCameraRepository(settings.CAMERA_REGISTRY_PATH))
    incident_service = IncidentService(SqliteIncidentRepository(database), settings.THUMBNAILS_DIR)
    alert_service = AlertService()

    monitoring_service = MonitoringService(
        pipeline,
        camera_service,
        incident_service,
        alert_service,
        face_service,
        settings_service,
        MonitoringConfig(
            recordings_dir=settings.RECORDINGS_DIR,
            capture_width=settings.CAPTURE_WIDTH,
            capture_height=settings.CAPTURE_HEIGHT,
            reconnect_seconds=settings.CAMERA_RECONNECT_SECONDS,
            analysis_max_fps=settings.ANALYSIS_MAX_FPS,
            pre_event_seconds=settings.PRE_EVENT_SECONDS,
            fallback_fps=settings.FALLBACK_RECORDING_FPS,
            grace_seconds=settings.EVENT_GRACE_SECONDS,
            max_event_seconds=settings.MAX_EVENT_SECONDS,
            min_suspicious_frames=profile.min_suspicious_frames,
            min_unknown_frames=profile.min_unknown_frames,
            known_override_ratio=profile.known_override_ratio,
        ),
    )

    return AppContext(
        database=database,
        auth_service=auth_service,
        user_service=UserService(user_repository, auth_service),
        camera_service=camera_service,
        face_service=face_service,
        incident_service=incident_service,
        alert_service=alert_service,
        settings_service=settings_service,
        monitoring_service=monitoring_service,
    )


def _import_legacy_faces(face_service: FaceService) -> None:
    """Jednorazowy import bazy twarzy z prototypu (data/face_database.pkl)."""
    legacy_path = settings.LEGACY_FACE_DB_PATH
    if not legacy_path.exists() or face_service.list_persons():
        return
    try:
        face_service.import_legacy_pickle(legacy_path)
        legacy_path.rename(legacy_path.with_suffix(".pkl.imported"))
    except Exception:
        logger.exception("Nie udało się zaimportować %s", legacy_path)
