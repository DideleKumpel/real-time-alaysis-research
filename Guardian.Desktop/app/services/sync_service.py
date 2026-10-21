"""Synchronizacja z Guardian.API w tle — monitoring, nagrywanie i rozpoznawanie nigdy na nią nie czekają.

Jeden wątek; pętla co kilka sekund, każde zadanie ma własny harmonogram:
- heartbeat (60 s), wysyłka incydentów (metadane → nagranie → miniatura), kolejka zmian (outbox),
- synchronizacja bazy twarzy (30 s, 304 gdy bez zmian).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Callable

from app.api.connection import ApiConnection
from app.api.device import DeviceApi
from app.api.errors import ApiError, ApiUnavailable, DeviceRevoked
from app.api.session import SessionExpired, UserSession
from app.models.app_settings import AiSettings
from app.models.camera import Camera
from app.models.incident import Incident, IncidentStatus, UploadState
from app.repositories.face_repository import FaceRepository
from app.repositories.incident_repository import IncidentRepository
from app.repositories.outbox_repository import OutboxEntry, OutboxRepository
from app.services.face_service import OUTBOX_SAMPLE_DELETE, FaceService
from app.services.face_sync import FaceSynchronizer
from app.services.incident_service import OUTBOX_INCIDENT_DELETE, OUTBOX_INCIDENT_STATUS, review_payload
from app.utils.mp4_faststart import Mp4Error, faststart_in_place
from core.logger import get_logger

logger = get_logger(__name__)

OUTBOX_CAMERAS = "cameras"
OUTBOX_SETTINGS = "settings"

RETRY_AFTER_CLIENT_ERROR = timedelta(hours=1)   # 4xx: dane odrzucone przez API — bez zapętlania
RETRY_NOT_FOUND = timedelta(minutes=5)          # 404: np. incydent jeszcze nie dotarł do API
WAIT_FOR_SESSION = timedelta(minutes=1)
MAX_OUTBOX_ATTEMPTS = 10
INCIDENTS_PER_ROUND = 5
MAX_BACKOFF_SECONDS = 300


def cameras_payload(cameras: list[Camera]) -> dict:
    return {"cameras": [{"localId": camera.id, "name": camera.name} for camera in cameras]}


def settings_payload(settings: AiSettings) -> dict:
    return {"sensitivity": settings.sensitivity, "faceModel": settings.face_model,
            "yoloModel": settings.yolo_model[:64], "augmentation": settings.augmentation}


def iso_utc(value: datetime) -> str:
    """Lokalny czas (naiwny) → ISO 8601 w UTC, jak oczekuje API."""
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


class SyncState(str, Enum):
    NOT_PAIRED = "not_paired"
    CONNECTING = "connecting"
    ONLINE = "online"
    OFFLINE = "offline"
    REVOKED = "revoked"

    @property
    def label(self) -> str:
        return {
            "not_paired": "Stacja niesparowana",
            "connecting": "Łączenie z serwerem…",
            "online": "Połączono z serwerem",
            "offline": "Brak połączenia z serwerem",
            "revoked": "Stacja odłączona od rodziny",
        }[self.value]


@dataclass(frozen=True)
class SyncStatus:
    state: SyncState
    pending_incidents: int = 0
    pending_changes: int = 0
    last_error: str | None = None
    last_success: datetime | None = None


class _NeedsUserSession(Exception):
    """Operacja wymaga sesji użytkownika (np. zmiana statusu incydentu) — poczeka na zalogowanie."""


class SyncService:
    def __init__(
        self,
        connection: ApiConnection,
        faces: FaceService,
        face_sync: FaceSynchronizer,
        face_repository: FaceRepository,
        incidents: IncidentRepository,
        outbox: OutboxRepository,
        *,
        app_version: str,
        session_provider: Callable[[], UserSession | None],
        loop_seconds: float = 5.0,
        heartbeat_seconds: float = 60.0,
        face_sync_seconds: float = 30.0,
        clock: Callable[[], datetime] = datetime.now,
    ):
        self.connection = connection
        self.faces = faces
        self.face_sync = face_sync
        self.face_repository = face_repository
        self.incidents = incidents
        self.outbox = outbox
        self.app_version = app_version
        self.session_provider = session_provider
        self.loop_seconds = loop_seconds
        self.heartbeat_interval = timedelta(seconds=heartbeat_seconds)
        self.face_sync_interval = timedelta(seconds=face_sync_seconds)
        self.clock = clock

        self._state = SyncState.CONNECTING if connection.is_paired else SyncState.NOT_PAIRED
        self._last_error: str | None = None
        self._last_success: datetime | None = None
        self._retry_at = datetime.min
        self._backoff_seconds = 0.0
        self._next_heartbeat = datetime.min
        self._next_face_sync = datetime.min
        self._face_version: int | None = None
        self._face_model: str | None = None
        self._api: DeviceApi | None = None
        self._api_key: str | None = None

        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._tick_lock = threading.Lock()

    # --- sterowanie -------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self.wake()
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="api-sync", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def wake(self) -> None:
        """Natychmiastowa runda (np. po zmianie w UI); po błędzie sieci przerywa oczekiwanie na ponowienie."""
        self._retry_at = datetime.min
        self._wake.set()

    def request_face_sync(self) -> None:
        self._next_face_sync = datetime.min
        self.wake()

    def reset(self) -> None:
        """Po ponownym parowaniu (inna stacja/rodzina): nowy klucz i pełna migawka twarzy."""
        self._state = SyncState.CONNECTING if self.connection.is_paired else SyncState.NOT_PAIRED
        self._face_version = self._face_model = None
        self._next_heartbeat = self._next_face_sync = datetime.min
        self.wake()

    @property
    def status(self) -> SyncStatus:
        try:
            pending_incidents = self.incidents.count_pending_upload()
            pending_changes = self.outbox.count()
        except Exception:  # zamknięta baza przy wyłączaniu aplikacji
            pending_incidents = pending_changes = 0
        return SyncStatus(self._state, pending_incidents, pending_changes, self._last_error, self._last_success)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.run_once()
            except Exception:
                logger.exception("Nieoczekiwany błąd synchronizacji")
            self._wake.wait(self.loop_seconds)
            self._wake.clear()

    # --- runda synchronizacji ----------------------------------------------------------

    def run_once(self) -> None:
        with self._tick_lock:
            credentials = self.connection.credentials
            if credentials is None:
                self._state = SyncState.NOT_PAIRED
                return
            now = self.clock()
            if self._state is SyncState.REVOKED or now < self._retry_at:
                return

            api = self._device_api()
            try:
                if now >= self._next_heartbeat:
                    api.heartbeat(self.app_version)
                    self._next_heartbeat = now + self.heartbeat_interval
                self._upload_incidents(api, now)
                self._process_outbox(api, now)
                if now >= self._next_face_sync:
                    self._next_face_sync = now + self.face_sync_interval
                    self._sync_faces(api)
            except DeviceRevoked:
                logger.warning("Stacja została odłączona w API — synchronizacja wstrzymana")
                self._state = SyncState.REVOKED
                self._last_error = "Stacja została odłączona — sparuj ją ponownie."
                return
            except ApiUnavailable as exc:
                self._go_offline(now, str(exc))
                return

            if self._state is not SyncState.ONLINE:
                logger.info("Połączono z API")
            self._state = SyncState.ONLINE
            self._last_error = None
            self._last_success = now
            self._backoff_seconds = 0.0

    def _go_offline(self, now: datetime, error: str) -> None:
        """Backoff 2 s → 4 s → … maks. 5 min; dane czekają lokalnie."""
        self._backoff_seconds = min(MAX_BACKOFF_SECONDS, max(2.0, self._backoff_seconds * 2))
        self._retry_at = now + timedelta(seconds=self._backoff_seconds)
        if self._state is not SyncState.OFFLINE:
            logger.warning("Brak połączenia z API (%s) — ponowienie za %.0f s", error, self._backoff_seconds)
        self._state = SyncState.OFFLINE
        self._last_error = error

    def _device_api(self) -> DeviceApi:
        credentials = self.connection.credentials
        if self._api is None or self._api_key != credentials.api_key:
            if self._api is not None:
                self._api.client.close()
            self._api = self.connection.new_device_api()
            self._api_key = credentials.api_key
        return self._api

    # --- incydenty -----------------------------------------------------------------------

    def _upload_incidents(self, api: DeviceApi, now: datetime) -> None:
        for incident in self.incidents.list_pending_upload(now, INCIDENTS_PER_ROUND):
            try:
                self._upload_incident(api, incident)
            except (ApiUnavailable, DeviceRevoked):
                raise
            except (ApiError, OSError) as exc:
                incident.sync_attempts += 1
                incident.last_sync_error = str(exc)
                incident.next_sync_at = now + RETRY_AFTER_CLIENT_ERROR
                self.incidents.update_upload(incident)
                logger.warning("Wysyłka incydentu #%s nie powiodła się: %s", incident.id, exc)

    def _upload_incident(self, api: DeviceApi, incident: Incident) -> None:
        """Każdy etap jest idempotentny, a stan zapisywany po sukcesie — przerwana wysyłka wznawia się od etapu."""
        if incident.upload_state is UploadState.NEW:
            api.create_incident(self._incident_payload(incident))
            self._advance(incident, UploadState.METADATA)
            if incident.status is not IncidentStatus.NEW or incident.note:  # oznaczony zanim dotarł do API
                self.outbox.enqueue(OUTBOX_INCIDENT_STATUS, review_payload(incident))

        if incident.upload_state is UploadState.METADATA:
            self._upload_file(api, incident, "video", incident.video_path, "video/mp4")
            self._advance(incident, UploadState.VIDEO)

        if incident.upload_state is UploadState.VIDEO:
            self._upload_file(api, incident, "thumbnail", incident.thumbnail_path, "image/jpeg")
            self._advance(incident, UploadState.DONE)
            logger.info("Incydent #%s wysłany do API", incident.id)

    def _upload_file(self, api: DeviceApi, incident: Incident, kind: str, path: str | None, content_type: str) -> None:
        if not path or not Path(path).exists():
            return
        if kind == "video":
            self._prepare_for_streaming(Path(path))
        try:
            api.upload_incident_file(incident.remote_id, kind, Path(path), content_type)
        except ApiError as exc:
            if exc.status not in (413, 415):  # za duży / zły format — ten plik nigdy nie przejdzie
                raise
            logger.warning("Pominięto plik %s incydentu #%s: %s", kind, incident.id, exc)
            incident.last_sync_error = str(exc)

    @staticmethod
    def _prepare_for_streaming(path: Path) -> None:
        """Indeks MP4 przed danymi — wideo na telefonie startuje bez pobierania końca pliku."""
        try:
            if faststart_in_place(path):
                logger.info("Nagranie %s przygotowane do odtwarzania strumieniowego", path.name)
        except (Mp4Error, OSError) as exc:
            logger.warning("Nie udało się przenieść indeksu MP4 w %s (%s) — wysyłam bez zmian", path.name, exc)

    def _advance(self, incident: Incident, state: UploadState) -> None:
        incident.upload_state = state
        incident.sync_attempts = 0
        incident.next_sync_at = None
        if state is not UploadState.DONE:
            incident.last_sync_error = None
        self.incidents.update_upload(incident)

    def _incident_payload(self, incident: Incident) -> dict:
        return {
            "id": incident.remote_id,
            "cameraLocalId": incident.camera_id,
            "reason": incident.reason.api_value,
            "startedAt": iso_utc(incident.started_at),
            "endedAt": iso_utc(max(incident.ended_at, incident.started_at)),
            "personsCount": max(0, min(incident.persons_count, 50)),
            "recognizedIdentityIds": self.face_repository.remote_ids_for_names(incident.recognized_names),
        }

    # --- kolejka zmian (outbox) ------------------------------------------------------------

    def _process_outbox(self, api: DeviceApi, now: datetime) -> None:
        for entry in self.outbox.due(now, 20):
            try:
                self._handle(api, entry)
            except (ApiUnavailable, DeviceRevoked):
                raise
            except (_NeedsUserSession, SessionExpired):
                self.outbox.defer(entry.id, now + WAIT_FOR_SESSION, "Czeka na zalogowanie użytkownika", entry.attempts)
                continue
            except ApiError as exc:
                attempts = entry.attempts + 1
                if attempts >= MAX_OUTBOX_ATTEMPTS:
                    logger.error("Porzucono zmianę %s po %d próbach: %s", entry.kind, attempts, exc)
                    self.outbox.complete(entry.id)
                else:
                    delay = RETRY_NOT_FOUND if exc.status == 404 else RETRY_AFTER_CLIENT_ERROR
                    self.outbox.defer(entry.id, now + delay, str(exc), attempts)
                continue
            self.outbox.complete(entry.id)

    def _handle(self, api: DeviceApi, entry: OutboxEntry) -> None:
        payload = entry.payload
        if entry.kind == OUTBOX_CAMERAS:
            api.put_cameras(payload["cameras"])
        elif entry.kind == OUTBOX_SETTINGS:
            api.put_settings(payload)
        elif entry.kind == OUTBOX_SAMPLE_DELETE:
            self._ignore_not_found(lambda: api.delete_face_sample(payload["sampleId"]))
        elif entry.kind == OUTBOX_INCIDENT_STATUS:
            self._user_session().set_incident_status(payload["incidentId"], payload["status"], payload.get("note"))
        elif entry.kind == OUTBOX_INCIDENT_DELETE:
            session = self._user_session()
            self._ignore_not_found(lambda: session.delete_incident(payload["incidentId"]))
        else:
            logger.error("Nieznany typ zmiany w kolejce: %s — pomijam", entry.kind)

    def _user_session(self) -> UserSession:
        session = self.session_provider()
        if session is None or not session.is_authenticated:
            raise _NeedsUserSession()
        return session

    @staticmethod
    def _ignore_not_found(call: Callable[[], None]) -> None:
        """Usunięcie czegoś, czego już nie ma, to sukces."""
        try:
            call()
        except ApiError as exc:
            if exc.status != 404:
                raise

    # --- twarze --------------------------------------------------------------------------

    def _sync_faces(self, api: DeviceApi) -> None:
        model = self.faces.model_name
        self.face_sync.upload_new_samples(api)
        known_version = self._face_version if self._face_model == model else None
        snapshot = api.face_sync(known_version, model)
        if snapshot is not None:
            self.face_sync.apply_snapshot(snapshot, model)
            self._face_version, self._face_model = snapshot.version, model
            logger.info("Baza twarzy zsynchronizowana (wersja %d, %d osób)", snapshot.version, len(snapshot.identities))
        if self.face_sync.process_pending(api):
            self._next_face_sync = datetime.min  # wynik zmienia wersję — pobierz migawkę w kolejnej rundzie
        self.face_sync.fill_missing_embeddings(api)
        self.face_sync.download_missing_images(api)
