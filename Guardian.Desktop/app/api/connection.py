"""Stan połączenia aplikacji z API: adres serwera, klucz stacji i sesja administratora."""

from __future__ import annotations

from dataclasses import dataclass

from app.api.client import ApiClient
from app.api.credentials import CredentialStore, DeviceCredentials
from app.api.device import DeviceApi
from app.api.session import UserSession


@dataclass(frozen=True)
class ApiOptions:
    default_base_url: str
    connect_timeout: float = 5.0
    timeout: float = 30.0
    upload_timeout: float = 60.0
    verify_tls: bool = True


class ApiConnection:
    """Wspólne dla UI. Wątki w tle tworzą własnych klientów przez `new_device_api()`."""

    def __init__(self, store: CredentialStore, options: ApiOptions):
        self.store = store
        self.options = options
        self.credentials: DeviceCredentials | None = store.load()
        self.base_url = self.credentials.base_url if self.credentials else options.default_base_url
        self.session = UserSession(self.new_client())

    @property
    def is_paired(self) -> bool:
        return self.credentials is not None

    def new_client(self, base_url: str | None = None) -> ApiClient:
        o = self.options
        return ApiClient(base_url or self.base_url, connect_timeout=o.connect_timeout, timeout=o.timeout,
                         upload_timeout=o.upload_timeout, verify=o.verify_tls)

    def set_base_url(self, base_url: str) -> None:
        """Zmiana serwera (kreator) — kończy bieżącą sesję."""
        self.session.logout()
        self.base_url = base_url.rstrip("/")
        self.session = UserSession(self.new_client())

    def new_device_api(self) -> DeviceApi | None:
        credentials = self.credentials
        if credentials is None:
            return None
        return DeviceApi(self.new_client(credentials.base_url), credentials.api_key)

    def save_credentials(self, credentials: DeviceCredentials) -> None:
        self.store.save(credentials)
        self.credentials = credentials

    def forget_device(self) -> None:
        """Po odłączeniu stacji: klucz jest bezużyteczny, dane lokalne zostają."""
        self.store.clear()
        self.credentials = None
