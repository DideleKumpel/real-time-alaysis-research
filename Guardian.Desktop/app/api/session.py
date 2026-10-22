"""Sesja zalogowanego użytkownika (ekrany zarządzania). Tokeny są tylko w pamięci."""

from __future__ import annotations

import threading

import httpx

from app.api.client import ApiClient
from app.api.dto import (DeviceSummary, FaceIdentityDto, FamilyDetails, FamilyRef, MeDto, PairResult, parse_invitation,
                         parse_member)
from app.api.errors import ApiError
from app.models.user import Invitation, Member, UserRole
from core.logger import get_logger

logger = get_logger(__name__)


class SessionExpired(ApiError):
    def __init__(self):
        super().__init__(401, "unauthorized", "Sesja wygasła — zaloguj się ponownie.")


class UserSession:
    """Access token (15 min) odświeżany automatycznie refresh tokenem przy odpowiedzi 401."""

    def __init__(self, client: ApiClient):
        self.client = client
        self._access_token: str | None = None
        self._refresh_token: str | None = None
        self._lock = threading.RLock()

    @property
    def is_authenticated(self) -> bool:
        return self._refresh_token is not None

    # --- logowanie -----------------------------------------------------------------

    def login(self, email: str, password: str) -> MeDto:
        self._store(self.client.login(email.strip(), password))
        return self.me()

    def register(self, email: str, password: str, first_name: str, last_name: str) -> MeDto:
        self._store(self.client.register(email.strip(), password, first_name.strip(), last_name.strip()))
        return self.me()

    def logout(self) -> None:
        with self._lock:
            token, self._access_token, self._refresh_token = self._refresh_token, None, None
        if token:
            try:
                self.client.logout(token)
            except Exception:  # wylogowanie lokalne i tak się udało
                logger.info("Nie udało się unieważnić tokenu na serwerze (brak połączenia?)")

    def _store(self, auth: dict) -> None:
        with self._lock:
            self._access_token = auth["accessToken"]
            self._refresh_token = auth["refreshToken"]

    def _refresh(self, used_access_token: str | None) -> None:
        with self._lock:
            if self._access_token != used_access_token:
                return  # inny wątek już odświeżył token
            if self._refresh_token is None:
                raise SessionExpired()
            try:
                self._store(self.client.refresh(self._refresh_token))
            except ApiError:
                self._access_token = self._refresh_token = None
                raise SessionExpired() from None

    def call(self, method: str, path: str, **kwargs) -> httpx.Response:
        """Żądanie z tokenem; przy 401 jedno odświeżenie tokenu i ponowienie."""
        if not self.is_authenticated:
            raise SessionExpired()
        token = self._access_token
        try:
            return self.client.request(method, path, headers={"Authorization": f"Bearer {token}"}, **kwargs)
        except ApiError as exc:
            if exc.status != 401:
                raise
        self._refresh(token)
        return self.client.request(method, path, headers={"Authorization": f"Bearer {self._access_token}"}, **kwargs)

    # --- konto i rodziny -------------------------------------------------------------

    def me(self) -> MeDto:
        return MeDto.from_json(self.call("GET", "/me").json())

    # --- profil ----------------------------------------------------------------------

    def update_name(self, first_name: str, last_name: str) -> dict:
        return self.call("PATCH", "/me", json={"firstName": first_name, "lastName": last_name}).json()

    def change_email(self, email: str, password: str) -> dict:
        """Zmiana e-maila (loginu); wymaga obecnego hasła."""
        return self.call("POST", "/me/email", json={"email": email, "password": password}).json()

    def change_password(self, current_password: str, new_password: str) -> None:
        """API unieważnia wtedy wszystkie sesje (refresh tokeny) — trzeba zalogować się ponownie."""
        self.call("POST", "/me/password", json={"currentPassword": current_password, "newPassword": new_password})

    def create_family(self, name: str) -> FamilyRef:
        return FamilyRef.from_json(self.call("POST", "/families", json={"name": name}).json())

    def get_family(self, family_id: str) -> FamilyDetails:
        return FamilyDetails.from_json(self.call("GET", f"/families/{family_id}").json())

    def rename_family(self, family_id: str, name: str) -> FamilyRef:
        return FamilyRef.from_json(self.call("PATCH", f"/families/{family_id}", json={"name": name}).json())

    def delete_family(self, family_id: str) -> None:
        """Owner: usuwa rodzinę razem ze stacjami, incydentami i plikami (nieodwracalne)."""
        self.call("DELETE", f"/families/{family_id}")

    # --- stacje rodziny ----------------------------------------------------------------

    def pair_device(self, family_id: str, name: str) -> PairResult:
        return PairResult.from_json(self.call("POST", f"/families/{family_id}/devices", json={"name": name}).json())

    def list_devices(self, family_id: str) -> list[DeviceSummary]:
        return [DeviceSummary.from_json(d) for d in self.call("GET", f"/families/{family_id}/devices").json()]

    def rename_device(self, family_id: str, device_id: str, name: str) -> DeviceSummary:
        response = self.call("PATCH", f"/families/{family_id}/devices/{device_id}", json={"name": name})
        return DeviceSummary.from_json(response.json())

    def revoke_device(self, family_id: str, device_id: str) -> None:
        self.call("DELETE", f"/families/{family_id}/devices/{device_id}")

    # --- członkowie i zaproszenia ----------------------------------------------------

    def list_members(self, family_id: str) -> list[Member]:
        return [parse_member(m) for m in self.call("GET", f"/families/{family_id}/members").json()]

    def create_member(self, family_id: str, email: str, first_name: str, last_name: str, password: str,
                      role: UserRole) -> Member:
        body = {"email": email, "firstName": first_name, "lastName": last_name, "password": password, "role": role.value}
        return parse_member(self.call("POST", f"/families/{family_id}/members", json=body).json())

    def set_member_role(self, family_id: str, user_id: str, role: UserRole) -> Member:
        response = self.call("PATCH", f"/families/{family_id}/members/{user_id}", json={"role": role.value})
        return parse_member(response.json())

    def remove_member(self, family_id: str, user_id: str) -> None:
        self.call("DELETE", f"/families/{family_id}/members/{user_id}")

    def list_invitations(self, family_id: str) -> list[Invitation]:
        return [parse_invitation(i) for i in self.call("GET", f"/families/{family_id}/invitations").json()]

    def create_invitation(self, family_id: str, role: UserRole, email: str | None, expires_in_days: int) -> Invitation:
        body = {"role": role.value, "email": email or None, "expiresInDays": expires_in_days}
        return parse_invitation(self.call("POST", f"/families/{family_id}/invitations", json=body).json())

    def revoke_invitation(self, family_id: str, invitation_id: str) -> None:
        self.call("DELETE", f"/families/{family_id}/invitations/{invitation_id}")

    # --- profile twarzy --------------------------------------------------------------

    def create_face_identity(self, family_id: str, *, display_name: str | None = None,
                             user_id: str | None = None) -> FaceIdentityDto:
        body = {"displayName": display_name} if display_name is not None else {"userId": user_id}
        return FaceIdentityDto.from_json(self.call("POST", f"/families/{family_id}/face-identities", json=body).json())

    def delete_face_identity(self, family_id: str, identity_id: str) -> None:
        self.call("DELETE", f"/families/{family_id}/face-identities/{identity_id}")

    # --- incydenty -------------------------------------------------------------------

    def set_incident_status(self, incident_id: str, status: str, note: str | None = None) -> None:
        """`note=None` — notatka bez zmian; pusty napis — usunięcie notatki (zachowanie API)."""
        body = {"status": status}
        if note is not None:
            body["note"] = note
        self.call("PATCH", f"/incidents/{incident_id}/status", json=body)

    def delete_incident(self, incident_id: str) -> None:
        self.call("DELETE", f"/incidents/{incident_id}")
