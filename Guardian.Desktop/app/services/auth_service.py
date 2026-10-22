from __future__ import annotations

from typing import Callable, TypeVar

from app.api.connection import ApiConnection
from app.api.dto import MeDto
from app.api.errors import ApiError, ApiException, ApiUnavailable, describe
from app.models.user import User
from core.logger import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


class AuthError(Exception):
    """Błąd logowania / walidacji / uprawnień / połączenia (komunikat dla użytkownika)."""


class EmailNotConfirmed(AuthError):
    """Poprawne hasło, ale konto czeka na aktywację linkiem z e-maila — można wysłać link ponownie."""


def api_call(operation: Callable[[], T]) -> T:
    """Wykonuje wywołanie API i zamienia błędy na `AuthError` z czytelnym komunikatem."""
    try:
        return operation()
    except ApiException as exc:
        raise AuthError(describe(exc)) from exc


class ApiAuthService:
    """Logowanie kontem z Guardian.API.

    Rola użytkownika to jego rola w rodzinie, do której należy ta stacja — konto spoza tej rodziny
    nie ma dostępu do ekranów. Monitoring działa niezależnie od logowania.
    """

    def __init__(self, connection: ApiConnection):
        self.connection = connection
        self.current_user: User | None = None

    def login(self, email: str, password: str) -> User:
        credentials = self.connection.credentials
        if credentials is None:
            raise AuthError("Stacja nie jest sparowana z serwerem — uruchom kreator konfiguracji.")
        if not email.strip() or not password:
            raise AuthError("Wprowadź e-mail i hasło.")
        try:
            me = self.connection.session.login(email, password)
        except ApiUnavailable as exc:
            raise AuthError("Brak połączenia z serwerem — logowanie wymaga połączenia z API.") from exc
        except ApiError as exc:
            if exc.code == "email_not_confirmed":
                raise EmailNotConfirmed(describe(exc)) from exc
            raise AuthError(describe(exc)) from exc
        return self.adopt_session(me)

    def forgot_password(self, email: str) -> None:
        """Wysyła link do ustawienia nowego hasła (jeśli konto istnieje)."""
        if not email.strip() or "@" not in email:
            raise AuthError("Wpisz adres e-mail konta w polu powyżej.")
        api_call(lambda: self.connection.session.client.forgot_password(email.strip()))

    def resend_confirmation(self, email: str) -> None:
        if not email.strip():
            raise AuthError("Wpisz adres e-mail konta w polu powyżej.")
        api_call(lambda: self.connection.session.client.resend_confirmation(email.strip()))

    def adopt_session(self, me: MeDto) -> User:
        """Ustawia zalogowanego użytkownika na podstawie sesji (logowanie albo kreator)."""
        credentials = self.connection.credentials
        family = me.family(credentials.family_id) if credentials else None
        if family is None:
            self.connection.session.logout()
            name = credentials.family_name if credentials else "?"
            raise AuthError(f"To konto nie należy do rodziny tej stacji („{name}”).")
        self.current_user = me.as_user(family)
        logger.info("Zalogowano: %s (%s)", me.email, family.role.value)
        return self.current_user

    def logout(self) -> None:
        """Najpierw lokalnie (ekrany od razu niedostępne), potem unieważnienie tokenu na serwerze."""
        self.current_user = None
        self.connection.session.logout()

    def require_admin(self) -> User:
        if self.current_user is None or not self.current_user.is_admin:
            raise AuthError("Ta operacja wymaga uprawnień administratora.")
        return self.current_user
