from __future__ import annotations


class ApiException(Exception):
    """Wspólna baza błędów komunikacji z API."""


class ApiUnavailable(ApiException):
    """Brak połączenia, przekroczony czas albo błąd serwera (5xx) — operację można ponowić później."""


class ApiError(ApiException):
    """Odpowiedź 4xx z ProblemDetails. `code` to stały identyfikator błędu z API (np. `email_taken`)."""

    def __init__(self, status: int, code: str, message: str, errors: dict[str, list[str]] | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.errors = errors or {}

    def __str__(self) -> str:
        details = "; ".join(msg for messages in self.errors.values() for msg in messages)
        return f"{self.message} ({details})" if details else self.message


class DeviceRevoked(ApiError):
    """401 na kluczu stacji: stacja została odłączona albo klucz wymieniono — potrzebne ponowne parowanie."""


# Komunikaty dla użytkownika dla znanych kodów błędów API.
_MESSAGES = {
    "invalid_credentials": "Nieprawidłowy e-mail lub hasło.",
    "account_disabled": "Konto zostało zablokowane.",
    "email_taken": "Konto z tym adresem e-mail już istnieje.",
    "insufficient_role": "Brak uprawnień do tej operacji.",
    "last_owner": "W rodzinie musi zostać co najmniej jeden właściciel.",
    "already_member": "Ta osoba już należy do rodziny.",
    "invitation_expired": "Zaproszenie wygasło lub zostało użyte.",
    "invalid_refresh_token": "Sesja wygasła — zaloguj się ponownie.",
    "unauthorized": "Sesja wygasła — zaloguj się ponownie.",
    "invalid_device_key": "Stacja została odłączona — sparuj ją ponownie.",
    "email_not_confirmed": "Konto nie zostało aktywowane — kliknij link z e-maila aktywacyjnego.",
    "invalid_token": "Link jest nieprawidłowy, wygasł albo został już użyty.",
}


class ConfirmationRequired(ApiException):
    """Rejestracja przyjęta (202), ale logowanie dopiero po kliknięciu linku aktywacyjnego z e-maila."""

    def __init__(self, email: str):
        super().__init__(f"Konto założone. Na adres {email} wysłaliśmy link aktywacyjny — kliknij go, a potem się zaloguj.")
        self.email = email


def describe(error: Exception) -> str:
    """Czytelny komunikat dla interfejsu."""
    if isinstance(error, ApiUnavailable):
        return "Brak połączenia z serwerem Guardian — spróbuj ponownie później."
    if isinstance(error, ApiError):
        known = _MESSAGES.get(error.code)
        return known if known and not error.errors else str(error)
    return str(error)
