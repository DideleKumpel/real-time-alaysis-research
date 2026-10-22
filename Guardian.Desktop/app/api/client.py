"""Niskopoziomowy klient HTTP: adres serwera, timeouty i zamiana odpowiedzi na wyjątki.

Każdy wątek (UI, synchronizacja w tle) używa własnej instancji `ApiClient`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import httpx

from app.api.errors import ApiError, ApiUnavailable, ConfirmationRequired

API_PREFIX = "/api/v1"
CHUNK_SIZE = 256 * 1024


class ApiClient:
    def __init__(
        self,
        base_url: str,
        *,
        connect_timeout: float = 5.0,
        timeout: float = 30.0,
        upload_timeout: float = 60.0,
        verify: bool = True,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.upload_timeout = httpx.Timeout(upload_timeout, connect=connect_timeout)
        self._http = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=connect_timeout),
            verify=verify,
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def request(self, method: str, path: str, *, api: bool = True, **kwargs) -> httpx.Response:
        """Wysyła żądanie; 4xx → `ApiError`, brak połączenia/5xx → `ApiUnavailable`. 304 nie jest błędem."""
        url = f"{API_PREFIX}{path}" if api else path
        try:
            response = self._http.request(method, url, **kwargs)
        except httpx.TransportError as exc:  # brak połączenia, timeout, błąd TLS
            raise ApiUnavailable(f"{type(exc).__name__}: {exc}") from exc

        if response.status_code >= 500:
            raise ApiUnavailable(f"Serwer zwrócił {response.status_code}")
        if 300 <= response.status_code < 400 and response.status_code != 304:
            # np. UseHttpsRedirection: http → https — klient nie podąża za przekierowaniami (POST, klucz w nagłówku)
            target = response.headers.get("Location", "?")
            raise ApiError(response.status_code, "redirect",
                           f"Serwer przekierowuje na {target} — wpisz w ustawieniach ten adres zamiast {self.base_url}.")
        if response.status_code >= 400:
            raise error_from_response(response)
        return response

    # --- endpointy publiczne -------------------------------------------------------

    def health(self) -> bool:
        return self.request("GET", "/health", api=False).text.strip() == "Healthy"

    def login(self, email: str, password: str) -> dict:
        return self.request("POST", "/auth/login", json={"email": email, "password": password}).json()

    def register(self, email: str, password: str, first_name: str, last_name: str) -> dict:
        """201 — konto i sesja; 202 — konto czeka na aktywację linkiem z e-maila (`ConfirmationRequired`)."""
        body = {"email": email, "password": password, "firstName": first_name, "lastName": last_name}
        response = self.request("POST", "/auth/register", json=body)
        if response.status_code == 202:
            raise ConfirmationRequired(response.json().get("email", email))
        return response.json()

    def forgot_password(self, email: str) -> None:
        """Link do ustawienia nowego hasła (odpowiedź zawsze taka sama — nie zdradza, czy konto istnieje)."""
        self.request("POST", "/auth/forgot-password", json={"email": email})

    def resend_confirmation(self, email: str) -> None:
        self.request("POST", "/auth/resend-confirmation", json={"email": email})

    def refresh(self, refresh_token: str) -> dict:
        return self.request("POST", "/auth/refresh", json={"refreshToken": refresh_token}).json()

    def logout(self, refresh_token: str) -> None:
        self.request("POST", "/auth/logout", json={"refreshToken": refresh_token})


def error_from_response(response: httpx.Response, error_type: type[ApiError] = ApiError) -> ApiError:
    """ProblemDetails z API: `code` (stały identyfikator), `title` (komunikat), `errors` (walidacja)."""
    try:
        problem = response.json()
    except ValueError:
        problem = {}
    if not isinstance(problem, dict):
        problem = {}
    return error_type(
        response.status_code,
        problem.get("code") or f"http_{response.status_code}",
        problem.get("title") or response.reason_phrase,
        problem.get("errors"),
    )


def file_chunks(path: Path) -> Iterator[bytes]:
    """Strumieniowa wysyłka pliku — nagranie nie jest wczytywane w całości do pamięci."""
    with path.open("rb") as file:
        while chunk := file.read(CHUNK_SIZE):
            yield chunk
