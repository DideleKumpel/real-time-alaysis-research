"""Ustawienia rodziny i stacji (administrator): nazwa rodziny, nazwy stacji, odłączanie stacji, usunięcie rodziny."""

from __future__ import annotations

from dataclasses import dataclass, replace

from app.api.connection import ApiConnection
from app.api.credentials import DeviceCredentials
from app.api.dto import DeviceSummary, FamilyDetails
from app.models.user import UserRole
from app.services.auth_service import ApiAuthService, AuthError, api_call
from core.logger import get_logger

logger = get_logger(__name__)

MAX_NAME_LENGTH = 100  # jak w API


@dataclass(frozen=True)
class FamilyOverview:
    family: FamilyDetails
    devices: list[DeviceSummary]  # aktywne najpierw, ta stacja na początku


class FamilyService:
    """Wszystkie metody wykonują żądania sieciowe — widoki wołają je w tle. Uprawnienia sprawdza też API."""

    def __init__(self, connection: ApiConnection, auth: ApiAuthService):
        self.connection = connection
        self.auth = auth

    @property
    def credentials(self) -> DeviceCredentials:
        credentials = self.connection.credentials
        if credentials is None:
            raise AuthError("Stacja nie jest sparowana z serwerem.")
        return credentials

    @property
    def this_device_id(self) -> str | None:
        credentials = self.connection.credentials
        return credentials.device_id if credentials else None

    def load(self) -> FamilyOverview:
        self.auth.require_admin()
        family_id = self.credentials.family_id
        session = self.connection.session
        family = api_call(lambda: session.get_family(family_id))
        devices = api_call(lambda: session.list_devices(family_id))
        this = self.this_device_id
        devices.sort(key=lambda d: (d.id != this, d.is_revoked, d.name.lower()))
        if family.name != self.credentials.family_name:  # zmieniona np. z innej stacji
            self._update_credentials(family_name=family.name)
        current = next((d for d in devices if d.id == this), None)
        if current is not None and current.name != self.credentials.device_name:
            self._update_credentials(device_name=current.name)
        return FamilyOverview(family, devices)

    def rename_family(self, name: str) -> str:
        self.auth.require_admin()
        name = _valid_name(name, "rodziny")
        family_id = self.credentials.family_id
        result = api_call(lambda: self.connection.session.rename_family(family_id, name))
        self._update_credentials(family_name=result.name)
        logger.info("Zmieniono nazwę rodziny na „%s”", result.name)
        return result.name

    def rename_device(self, device_id: str, name: str) -> str:
        self.auth.require_admin()
        name = _valid_name(name, "stacji")
        family_id = self.credentials.family_id
        result = api_call(lambda: self.connection.session.rename_device(family_id, device_id, name))
        if device_id == self.this_device_id:
            self._update_credentials(device_name=result.name)
        logger.info("Zmieniono nazwę stacji %s na „%s”", device_id, result.name)
        return result.name

    def revoke_device(self, device_id: str) -> None:
        self.auth.require_admin()
        if device_id == self.this_device_id:
            raise AuthError("Nie można odłączyć stacji, na której jesteś zalogowany — zrób to z innej stacji.")
        family_id = self.credentials.family_id
        api_call(lambda: self.connection.session.revoke_device(family_id, device_id))
        logger.info("Odłączono stację %s", device_id)

    def delete_family(self, confirmation: str) -> None:
        """Tylko właściciel; `confirmation` musi być nazwą rodziny. Po usunięciu klucz tej stacji jest bezużyteczny."""
        user = self.auth.require_admin()
        if user.role is not UserRole.OWNER:
            raise AuthError("Rodzinę może usunąć tylko jej właściciel.")
        credentials = self.credentials
        if (confirmation or "").strip() != credentials.family_name:
            raise AuthError("Wpisana nazwa nie zgadza się z nazwą rodziny — rodzina nie została usunięta.")
        api_call(lambda: self.connection.session.delete_family(credentials.family_id))
        logger.warning("Usunięto rodzinę „%s” (%s)", credentials.family_name, credentials.family_id)

    def _update_credentials(self, **changes) -> None:
        self.connection.save_credentials(replace(self.credentials, **changes))


def _valid_name(name: str, what: str) -> str:
    name = (name or "").strip()
    if not name:
        raise AuthError(f"Podaj nazwę {what}.")
    if len(name) > MAX_NAME_LENGTH:
        raise AuthError(f"Nazwa {what} może mieć najwyżej {MAX_NAME_LENGTH} znaków.")
    return name
