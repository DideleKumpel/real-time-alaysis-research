"""Składanie zależności aplikacji (jedyne miejsce, które zna konkretne implementacje).

Dane lokalne (SQLite/JSON) to cache i kolejka wysyłki; źródłem prawdy dla kont, rodzin i profili
twarzy jest Guardian.API. Ustawienia AI i lista kamer są konfiguracją stacji — wysyłane do API.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from ai.face_embedder import FaceEmbedder
from ai.face_matcher import FaceMatcher
from ai.motion_detector import MotionDetector
from ai.pipeline import MonitoringPipeline
from ai.yolo_detector import YoloDetector
from app.api.connection import ApiConnection, ApiOptions
from app.api.credentials import CredentialStore
from app.config import settings
from app.repositories.camera_repository import JsonCameraRepository
from app.repositories.database import Database
from app.repositories.face_repository import SqliteFaceRepository
from app.repositories.incident_repository import SqliteIncidentRepository
from app.repositories.outbox_repository import SqliteOutboxRepository
from app.repositories.settings_repository import JsonSettingsRepository
from app.services.alert_service import AlertService
from app.services.auth_service import ApiAuthService
from app.services.camera_service import CameraService
from app.services.face_service import FaceService
from app.services.face_sync import FaceSynchronizer
from app.services.family_face_service import FamilyFaceService
from app.services.incident_service import IncidentService
from app.services.monitoring_service import MonitoringConfig, MonitoringService
from app.services.idle_logout_service import IdleLogoutService
from app.services.family_service import FamilyService
from app.services.profile_service import ProfileService
from app.services.settings_service import SettingsService
from app.services.setup_service import SetupService
from app.services.sync_service import OUTBOX_CAMERAS, OUTBOX_SETTINGS, SyncService, cameras_payload, settings_payload
from app.services.user_service import ApiUserService
from core.logger import configure_logging, get_logger

logger = get_logger(__name__)


@dataclass
class AppContext:
    database: Database
    connection: ApiConnection
    auth_service: ApiAuthService
    user_service: ApiUserService
    camera_service: CameraService
    face_service: FaceService
    family_face_service: FamilyFaceService
    incident_service: IncidentService
    alert_service: AlertService
    settings_service: SettingsService
    monitoring_service: MonitoringService
    sync_service: SyncService
    setup_service: SetupService
    idle_logout: IdleLogoutService
    profile_service: ProfileService
    family_service: FamilyService

    def shutdown(self) -> None:
        self.monitoring_service.stop()
        self.sync_service.stop()
        self.database.close()


def bootstrap_application() -> AppContext:
    """Tworzy serwisy. Modele AI ładuje dopiero `monitoring_service.start()` (w tle)."""
    configure_logging(settings.LOGS_DIR)

    database = Database(settings.DATABASE_PATH)
    outbox = SqliteOutboxRepository(database)
    face_repository = SqliteFaceRepository(database)
    incident_repository = SqliteIncidentRepository(database)

    connection = ApiConnection(
        CredentialStore(settings.DEVICE_CREDENTIALS_PATH),
        ApiOptions(
            default_base_url=settings.API_DEFAULT_URL,
            connect_timeout=settings.API_CONNECT_TIMEOUT,
            timeout=settings.API_TIMEOUT,
            upload_timeout=settings.API_UPLOAD_TIMEOUT,
            verify_tls=settings.API_VERIFY_TLS,
        ),
    )

    # Zmiany konfiguracji stacji trafiają do kolejki wysyłki (wystarczy najnowszy stan).
    settings_service = SettingsService(
        JsonSettingsRepository(settings.APP_SETTINGS_PATH),
        on_change=lambda ai: outbox.enqueue(OUTBOX_SETTINGS, settings_payload(ai), replace_pending=True),
    )
    camera_service = CameraService(
        JsonCameraRepository(settings.CAMERA_REGISTRY_PATH),
        on_change=lambda cameras: outbox.enqueue(OUTBOX_CAMERAS, cameras_payload(cameras), replace_pending=True),
    )
    ai_settings = settings_service.current
    profile = settings_service.profile

    # Jedna blokada dla YOLO (PyTorch) i DeepFace (TensorFlow): równoległe wywołania obu
    # bibliotek z różnych wątków (kamery, synchronizacja twarzy) powodowały crash procesu na Windows.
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
        face_repository,
        detector,
        embedder,
        settings.FACES_DIR,
        min_face_size=settings.MIN_FACE_SIZE,
        face_margin=settings.FACE_CROP_MARGIN,
        use_augmentation=ai_settings.augmentation,
        outbox=outbox,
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

    auth_service = ApiAuthService(connection)
    incident_service = IncidentService(incident_repository, settings.THUMBNAILS_DIR, outbox)
    alert_service = AlertService()
    face_sync = FaceSynchronizer(face_service, face_repository)

    sync_service = SyncService(
        connection,
        face_service,
        face_sync,
        face_repository,
        incident_repository,
        outbox,
        app_version=settings.APP_VERSION,
        # zmiana statusu incydentu wymaga sesji użytkownika — czeka, aż ktoś się zaloguje
        session_provider=lambda: connection.session if auth_service.current_user is not None else None,
        loop_seconds=settings.SYNC_LOOP_SECONDS,
        heartbeat_seconds=settings.SYNC_HEARTBEAT_SECONDS,
        face_sync_seconds=settings.SYNC_FACES_SECONDS,
    )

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
        on_incident=sync_service.wake,
    )

    return AppContext(
        database=database,
        connection=connection,
        auth_service=auth_service,
        user_service=ApiUserService(connection, auth_service),
        camera_service=camera_service,
        face_service=face_service,
        family_face_service=FamilyFaceService(connection, auth_service, face_service, on_change=sync_service.request_face_sync),
        incident_service=incident_service,
        alert_service=alert_service,
        settings_service=settings_service,
        monitoring_service=monitoring_service,
        sync_service=sync_service,
        setup_service=SetupService(connection, auth_service, face_service, face_sync, incident_repository, outbox,
                                   camera_service, settings_service, sync_service),
        idle_logout=IdleLogoutService(settings.STATION_SETTINGS_PATH),
        profile_service=ProfileService(connection, auth_service),
        family_service=FamilyService(connection, auth_service),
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
