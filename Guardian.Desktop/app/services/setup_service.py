"""Kreator pierwszego uruchomienia: serwer → konto → rodzina → parowanie stacji → import danych lokalnych."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

from app.api.connection import ApiConnection
from app.api.credentials import DeviceCredentials
from app.api.dto import FamilyRef, MeDto
from app.models.person import Person, PersonKind
from app.models.user import Member, User
from app.repositories.incident_repository import IncidentRepository
from app.repositories.outbox_repository import OutboxRepository
from app.api.errors import ConfirmationRequired
from app.services.auth_service import ApiAuthService, AuthError, api_call
from app.services.camera_service import CameraService
from app.services.face_service import FaceService
from app.services.face_sync import FaceSynchronizer
from app.services.settings_service import SettingsService
from app.services.sync_service import OUTBOX_CAMERAS, OUTBOX_SETTINGS, SyncService, cameras_payload, settings_payload
from core.logger import get_logger

logger = get_logger(__name__)


class ImportKind(str, Enum):
    FAMILY = "family"  # osoba bez konta → profil rodzinny w API
    MEMBER = "member"  # domownik z kontem → profil jego konta
    SKIP = "skip"      # zostaje tylko lokalnie


@dataclass(frozen=True)
class ImportChoice:
    kind: ImportKind
    member: Member | None = None


@dataclass(frozen=True)
class ImportResult:
    persons: int
    samples: int
    incidents: int


Progress = Callable[[str], None]


class SetupService:
    def __init__(
        self,
        connection: ApiConnection,
        auth: ApiAuthService,
        faces: FaceService,
        face_sync: FaceSynchronizer,
        incidents: IncidentRepository,
        outbox: OutboxRepository,
        cameras: CameraService,
        settings: SettingsService,
        sync: SyncService,
    ):
        self.connection = connection
        self.auth = auth
        self.faces = faces
        self.face_sync = face_sync
        self.incidents = incidents
        self.outbox = outbox
        self.cameras = cameras
        self.settings = settings
        self.sync = sync

    # --- 1. serwer i 2. konto ------------------------------------------------------------

    def check_server(self, base_url: str) -> str:
        """Sprawdza adres (`GET /health`) i zwraca znormalizowany URL."""
        url = (base_url or "").strip().rstrip("/")
        if not url.startswith(("http://", "https://")):
            raise AuthError("Adres musi zaczynać się od http:// albo https://")
        client = self.connection.new_client(url)
        try:
            healthy = api_call(client.health)
        finally:
            client.close()
        if not healthy:
            raise AuthError("Serwer odpowiada, ale jego baza danych nie działa.")
        return url

    def sign_in(self, base_url: str, email: str, password: str) -> MeDto:
        self.connection.set_base_url(base_url)
        return api_call(lambda: self.connection.session.login(email, password))

    def register(self, base_url: str, email: str, password: str, first_name: str, last_name: str) -> MeDto | str:
        """MeDto — konto gotowe; str (komunikat) — serwer wymaga aktywacji konta linkiem z e-maila."""
        if not all(v.strip() for v in (email, password, first_name, last_name)):
            raise AuthError("Wypełnij wszystkie pola.")
        self.connection.set_base_url(base_url)

        def call():
            try:
                return self.connection.session.register(email, password, first_name, last_name)
            except ConfirmationRequired as pending:  # przed api_call — inaczej stałby się zwykłym błędem
                return str(pending)

        return api_call(call)

    # --- 3. rodzina i 4. stacja ------------------------------------------------------------

    @staticmethod
    def admin_families(me: MeDto) -> list[FamilyRef]:
        """Stację może sparować tylko administrator rodziny."""
        return [family for family in me.families if family.role.is_admin]

    def create_family(self, name: str) -> FamilyRef:
        if not (name or "").strip():
            raise AuthError("Podaj nazwę rodziny.")
        return api_call(lambda: self.connection.session.create_family(name.strip()))

    def pair(self, family: FamilyRef, device_name: str) -> DeviceCredentials:
        if not (device_name or "").strip():
            raise AuthError("Podaj nazwę stacji.")
        result = api_call(lambda: self.connection.session.pair_device(family.id, device_name.strip()))
        credentials = DeviceCredentials(
            base_url=self.connection.base_url,
            device_id=result.device_id,
            device_name=result.name,
            family_id=family.id,
            family_name=family.name,
            api_key=result.api_key,
        )
        self.connection.save_credentials(credentials)
        self.sync.reset()
        logger.info("Stacja sparowana: %s (rodzina %s)", result.name, family.name)
        return credentials

    # --- 5. import danych lokalnych ----------------------------------------------------------

    def persons_to_import(self) -> list[Person]:
        return [person for person in self.faces.list_persons() if person.remote_id is None]

    def family_members(self) -> list[Member]:
        credentials = self._credentials()
        return api_call(lambda: self.connection.session.list_members(credentials.family_id))

    def import_local_data(self, choices: dict[int, ImportChoice], send_history: bool, progress: Progress) -> ImportResult:
        """Jednorazowo przy parowaniu: osoby → profile w API, zdjęcia z istniejącymi wektorami, opcjonalnie historia.

        Lokalne konta nie są przenoszone (hasła nie trafiają do API).
        """
        credentials = self._credentials()
        chosen_members = [c.member.user_id for c in choices.values() if c.kind is ImportKind.MEMBER and c.member]
        if len(chosen_members) != len(set(chosen_members)):
            raise AuthError("Ten sam domownik został wybrany dla dwóch osób.")

        linked: list[int] = []
        session = self.connection.session
        for index, (person_id, choice) in enumerate(choices.items(), start=1):
            person = self.faces.get_person(person_id)
            if person is None or choice.kind is ImportKind.SKIP:
                continue
            progress(f"Profile twarzy: {index}/{len(choices)} ({person.name})")
            if choice.kind is ImportKind.MEMBER:
                identity = api_call(lambda: session.create_face_identity(credentials.family_id, user_id=choice.member.user_id))
                self.faces.link_person(person, identity.id, PersonKind.USER, choice.member.user_id)
            else:
                identity = api_call(lambda: session.create_face_identity(credentials.family_id, display_name=person.name))
                self.faces.link_person(person, identity.id, PersonKind.FAMILY, None)
            linked.append(person.id)

        api = self.connection.new_device_api()
        try:
            api_call(lambda: self.face_sync.upload_new_samples(
                api, lambda done, total: progress(f"Zdjęcia twarzy: {done}/{total}")))
        finally:
            api.client.close()

        # liczone po stanie, nie po wywołaniach — część zdjęć mógł już wysłać wątek synchronizacji
        samples = sum(1 for person_id in linked for sample in self.faces.list_samples(person_id) if sample.synced)
        incidents = self.incidents.queue_local_history() if send_history else 0
        self.faces.invalidate_cache()
        logger.info("Import danych lokalnych: %d osób, %d zdjęć, %d incydentów do wysłania", len(linked), samples, incidents)
        return ImportResult(len(linked), samples, incidents)

    # --- 6. gotowe ------------------------------------------------------------------------

    def finish(self) -> User:
        """Wysyła konfigurację stacji (kamery, ustawienia AI), loguje użytkownika i uruchamia synchronizację."""
        self.outbox.enqueue(OUTBOX_CAMERAS, cameras_payload(self.cameras.list_cameras()), replace_pending=True)
        self.outbox.enqueue(OUTBOX_SETTINGS, settings_payload(self.settings.current), replace_pending=True)
        me = api_call(self.connection.session.me)  # świeży profil — zawiera rodzinę utworzoną w kreatorze
        user = self.auth.adopt_session(me)
        self.sync.start()
        self.sync.request_face_sync()
        return user

    def _credentials(self) -> DeviceCredentials:
        if self.connection.credentials is None:
            raise AuthError("Stacja nie jest sparowana.")
        return self.connection.credentials
