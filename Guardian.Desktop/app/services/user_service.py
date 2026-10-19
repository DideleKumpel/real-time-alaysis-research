from __future__ import annotations

from app.models.user import User, UserRole
from app.repositories.user_repository import UserRepository
from app.services.auth_service import AuthError, AuthService, build_user
from core.logger import get_logger

logger = get_logger(__name__)


class UserService:
    """Zarządzanie członkami rodziny (operacje zmieniające wymagają administratora)."""

    def __init__(self, users: UserRepository, auth: AuthService):
        self.users = users
        self.auth = auth

    def list_users(self) -> list[User]:
        return self.users.list()

    def add_member(
        self, login: str, email: str, first_name: str, last_name: str, password: str, role: UserRole = UserRole.MEMBER
    ) -> User:
        self.auth.require_admin()
        if self.users.get_by_login(login.strip()) is not None:
            raise AuthError("Użytkownik o tym loginie już istnieje.")
        user = self.users.add(build_user(login, email, first_name, last_name, password, role))
        logger.info("Dodano użytkownika %s (%s)", user.login, user.role.value)
        return user

    def set_role(self, user_id: int, role: UserRole) -> User:
        self.auth.require_admin()
        user = self._get(user_id)
        if user.role is UserRole.ADMIN and role is not UserRole.ADMIN:
            self._ensure_not_last_admin(user)
        user.role = role
        self.users.update(user)
        if self.auth.current_user is not None and self.auth.current_user.id == user.id:
            self.auth.current_user = user  # sesja od razu widzi zmianę uprawnień
        return user

    def set_active(self, user_id: int, active: bool) -> User:
        current = self.auth.require_admin()
        user = self._get(user_id)
        if not active and user.id == current.id:
            raise AuthError("Nie możesz dezaktywować własnego konta.")
        if not active and user.is_admin:
            self._ensure_not_last_admin(user)
        user.is_active = active
        self.users.update(user)
        return user

    def delete_user(self, user_id: int) -> None:
        current = self.auth.require_admin()
        user = self._get(user_id)
        if user.id == current.id:
            raise AuthError("Nie możesz usunąć własnego konta.")
        if user.is_admin:
            self._ensure_not_last_admin(user)
        self.users.delete(user_id)
        logger.info("Usunięto użytkownika %s", user.login)

    def _get(self, user_id: int) -> User:
        user = self.users.get(user_id)
        if user is None:
            raise AuthError("Użytkownik nie istnieje.")
        return user

    def _ensure_not_last_admin(self, user: User) -> None:
        if user.is_active and self.users.count_admins() <= 1:
            raise AuthError("W systemie musi pozostać co najmniej jeden aktywny administrator.")
