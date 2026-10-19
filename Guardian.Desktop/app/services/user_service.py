from __future__ import annotations

from app.api.connection import ApiConnection
from app.models.user import Invitation, Member, UserRole
from app.services.auth_service import ApiAuthService, AuthError, api_call
from core.logger import get_logger

logger = get_logger(__name__)

INVITATION_DAYS = 7


class ApiUserService:
    """Członkowie rodziny stacji i zaproszenia — dane z API (wymaga połączenia).

    Wszystkie metody wykonują żądania sieciowe, więc widoki wołają je w tle.
    Uprawnienia sprawdza API; tutaj tylko szybka kontrola, żeby nie wysyłać zbędnych żądań.
    """

    def __init__(self, connection: ApiConnection, auth: ApiAuthService):
        self.connection = connection
        self.auth = auth

    @property
    def _family_id(self) -> str:
        user = self.auth.current_user
        if user is None:
            raise AuthError("Zaloguj się ponownie.")
        return user.family_id

    def list_members(self) -> list[Member]:
        members = api_call(lambda: self.connection.session.list_members(self._family_id))
        return sorted(members, key=lambda m: (list(UserRole).index(m.role), m.last_name.lower(), m.first_name.lower()))

    def add_member(self, email: str, first_name: str, last_name: str, password: str, role: UserRole = UserRole.MEMBER) -> Member:
        """Administrator zakłada konto domownikowi. Istniejące konto → zaproszenie."""
        self.auth.require_admin()
        if not all(value.strip() for value in (email, first_name, last_name, password)):
            raise AuthError("Wypełnij wszystkie pola.")
        member = api_call(lambda: self.connection.session.create_member(
            self._family_id, email.strip(), first_name.strip(), last_name.strip(), password, role))
        logger.info("Dodano członka rodziny %s (%s)", member.email, member.role.value)
        return member

    def set_role(self, user_id: str, role: UserRole) -> Member:
        self.auth.require_admin()
        member = api_call(lambda: self.connection.session.set_member_role(self._family_id, user_id, role))
        current = self.auth.current_user
        if current is not None and current.id == user_id:
            current.role = role  # sesja od razu widzi zmianę uprawnień
        return member

    def remove_member(self, user_id: str) -> None:
        current = self.auth.require_admin()
        if current.id == user_id:
            raise AuthError("Nie możesz usunąć z rodziny własnego konta.")
        api_call(lambda: self.connection.session.remove_member(self._family_id, user_id))

    def list_invitations(self) -> list[Invitation]:
        self.auth.require_admin()
        return api_call(lambda: self.connection.session.list_invitations(self._family_id))

    def create_invitation(self, role: UserRole, email: str | None = None) -> Invitation:
        self.auth.require_admin()
        return api_call(lambda: self.connection.session.create_invitation(
            self._family_id, role, (email or "").strip() or None, INVITATION_DAYS))

    def revoke_invitation(self, invitation_id: str) -> None:
        self.auth.require_admin()
        api_call(lambda: self.connection.session.revoke_invitation(self._family_id, invitation_id))
