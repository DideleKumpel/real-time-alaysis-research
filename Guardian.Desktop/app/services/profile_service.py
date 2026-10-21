"""Profil zalogowanego użytkownika: imię i nazwisko, e-mail (login), hasło — jak w aplikacji mobilnej."""

from __future__ import annotations

from dataclasses import replace

from app.api.connection import ApiConnection
from app.services.auth_service import ApiAuthService, AuthError, api_call
from app.models.user import User
from core.logger import get_logger

logger = get_logger(__name__)

MIN_PASSWORD_LENGTH = 8  # jak w API


class ProfileService:
    def __init__(self, connection: ApiConnection, auth: ApiAuthService):
        self.connection = connection
        self.auth = auth

    def _user(self) -> User:
        if self.auth.current_user is None:
            raise AuthError("Zaloguj się, aby zmienić profil.")
        return self.auth.current_user

    def update_name(self, first_name: str, last_name: str) -> User:
        user = self._user()
        first_name, last_name = first_name.strip(), last_name.strip()
        if not first_name or not last_name:
            raise AuthError("Podaj imię i nazwisko.")
        dto = api_call(lambda: self.connection.session.update_name(first_name, last_name))
        self.auth.current_user = replace(user, first_name=dto["firstName"], last_name=dto["lastName"])
        return self.auth.current_user

    def change_email(self, email: str, password: str) -> User:
        user = self._user()
        email = email.strip()
        if not email or "@" not in email:
            raise AuthError("Podaj poprawny adres e-mail.")
        if not password:
            raise AuthError("Potwierdź zmianę obecnym hasłem.")
        dto = api_call(lambda: self.connection.session.change_email(email, password))
        self.auth.current_user = replace(user, email=dto["email"])
        logger.info("Zmieniono e-mail konta na %s", dto["email"])
        return self.auth.current_user

    def change_password(self, current: str, new: str, repeat: str) -> User:
        """Po zmianie API unieważnia sesje — logujemy się od razu nowym hasłem, żeby nie wyrzucać użytkownika."""
        user = self._user()
        if not current:
            raise AuthError("Podaj obecne hasło.")
        if len(new) < MIN_PASSWORD_LENGTH:
            raise AuthError(f"Nowe hasło musi mieć co najmniej {MIN_PASSWORD_LENGTH} znaków.")
        if new != repeat:
            raise AuthError("Nowe hasła nie są takie same.")
        if new == current:
            raise AuthError("Nowe hasło musi się różnić od obecnego.")
        api_call(lambda: self.connection.session.change_password(current, new))
        logger.info("Zmieniono hasło konta %s", user.email)
        try:
            return self.auth.adopt_session(api_call(lambda: self.connection.session.login(user.email, new)))
        except AuthError:
            self.auth.current_user = None
            raise AuthError("Hasło zmienione, ale nie udało się zalogować ponownie — zaloguj się nowym hasłem.") from None
