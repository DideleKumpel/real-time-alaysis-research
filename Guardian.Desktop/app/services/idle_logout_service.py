"""Automatyczne wylogowanie po bezczynności. Dotyczy tylko zalogowanego użytkownika — monitoring kamer, analiza AI
i nagrywanie działają dalej (także na ekranie logowania)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from core.logger import get_logger

logger = get_logger(__name__)

DEFAULT_IDLE_MINUTES = 10
IDLE_MINUTES_CHOICES = (1, 2, 5, 10, 15, 30, 60)
WARNING_SECONDS = 30  # ostrzeżenie przed wylogowaniem


class IdleLogoutService:
    """Czas bezczynności (zapisany w `data/station_settings.json`) i licznik od ostatniej aktywności."""

    def __init__(self, path: str | Path, clock: Callable[[], float] = time.monotonic):
        self.path = Path(path)
        self.clock = clock
        self._minutes = self._load()
        self._last_activity = clock()

    # --- ustawienie ------------------------------------------------------------------

    @property
    def minutes(self) -> int:
        return self._minutes

    def set_minutes(self, minutes: int) -> None:
        if minutes not in IDLE_MINUTES_CHOICES:
            raise ValueError(f"Dozwolone wartości: {', '.join(map(str, IDLE_MINUTES_CHOICES))} min")
        self._minutes = minutes
        data = self._read()
        data["idleLogoutMinutes"] = minutes
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        self.touch()  # nowy czas liczony od teraz
        logger.info("Automatyczne wylogowanie po %s min bezczynności", minutes)

    def _read(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError) as exc:
            logger.error("Nie udało się wczytać %s: %s", self.path, exc)
            return {}

    def _load(self) -> int:
        minutes = self._read().get("idleLogoutMinutes", DEFAULT_IDLE_MINUTES)
        return minutes if minutes in IDLE_MINUTES_CHOICES else DEFAULT_IDLE_MINUTES

    # --- licznik ---------------------------------------------------------------------

    def touch(self) -> None:
        """Aktywność użytkownika (mysz, klawiatura) — licznik od nowa."""
        self._last_activity = self.clock()

    def seconds_left(self) -> float:
        return self._minutes * 60 - (self.clock() - self._last_activity)

    def is_expired(self) -> bool:
        return self.seconds_left() <= 0

    def should_warn(self) -> bool:
        return 0 < self.seconds_left() <= WARNING_SECONDS
