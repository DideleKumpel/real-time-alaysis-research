"""Poświadczenia stacji: klucz w Menedżerze poświadczeń Windows (keyring), reszta w data/device.json."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from core.logger import get_logger

logger = get_logger(__name__)

KEYRING_SERVICE = "Guardian.Desktop"


@dataclass(frozen=True)
class DeviceCredentials:
    base_url: str
    device_id: str
    device_name: str
    family_id: str
    family_name: str
    api_key: str


class CredentialStore:
    def __init__(self, path: str | Path, use_keyring: bool = True):
        self.path = Path(path)
        self.use_keyring = use_keyring

    def load(self) -> DeviceCredentials | None:
        if not self.path.exists():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            api_key = data.pop("api_key", None) or self._keyring_get(data["device_id"])
            if not api_key:
                logger.warning("Brak klucza stacji w Menedżerze poświadczeń — potrzebne ponowne parowanie")
                return None
            return DeviceCredentials(**data, api_key=api_key)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.error("Nie udało się wczytać %s: %s", self.path, exc)
            return None

    def save(self, credentials: DeviceCredentials) -> None:
        data = asdict(credentials)
        api_key = data.pop("api_key")
        if not self._keyring_set(credentials.device_id, api_key):
            if self.use_keyring:
                logger.warning("Menedżer poświadczeń niedostępny — klucz stacji zapisany w %s", self.path)
            data["api_key"] = api_key
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def clear(self) -> None:
        current = None
        try:
            current = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else None
        except (OSError, ValueError):
            pass
        if current and self.use_keyring:
            try:
                import keyring

                keyring.delete_password(KEYRING_SERVICE, current.get("device_id", ""))
            except Exception:
                pass
        self.path.unlink(missing_ok=True)

    def _keyring_get(self, device_id: str) -> str | None:
        if not self.use_keyring:
            return None
        try:
            import keyring

            return keyring.get_password(KEYRING_SERVICE, device_id)
        except Exception as exc:
            logger.warning("Odczyt z Menedżera poświadczeń nie powiódł się: %s", exc)
            return None

    def _keyring_set(self, device_id: str, api_key: str) -> bool:
        if not self.use_keyring:
            return False
        try:
            import keyring

            keyring.set_password(KEYRING_SERVICE, device_id, api_key)
            return True
        except Exception as exc:
            logger.warning("Zapis do Menedżera poświadczeń nie powiódł się: %s", exc)
            return False
