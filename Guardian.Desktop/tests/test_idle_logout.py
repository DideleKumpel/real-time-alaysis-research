"""Automatyczne wylogowanie po bezczynności: zapis czasu i licznik od ostatniej aktywności."""

import pytest

from app.services.idle_logout_service import DEFAULT_IDLE_MINUTES, WARNING_SECONDS, IdleLogoutService


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_expires_after_configured_time_and_activity_resets(tmp_path):
    clock = Clock()
    idle = IdleLogoutService(tmp_path / "station.json", clock=clock)
    assert idle.minutes == DEFAULT_IDLE_MINUTES

    clock.now += DEFAULT_IDLE_MINUTES * 60 - WARNING_SECONDS - 1
    assert not idle.should_warn() and not idle.is_expired()
    clock.now += 2
    assert idle.should_warn()  # ostatnie 30 s — ostrzeżenie

    idle.touch()  # ruch myszą
    assert not idle.should_warn() and idle.seconds_left() == DEFAULT_IDLE_MINUTES * 60

    clock.now += DEFAULT_IDLE_MINUTES * 60
    assert idle.is_expired()


def test_minutes_saved_and_validated(tmp_path):
    path = tmp_path / "station.json"
    path.write_text('{"other": 1}', encoding="utf-8")
    idle = IdleLogoutService(path, clock=Clock())

    idle.set_minutes(2)
    with pytest.raises(ValueError):
        idle.set_minutes(7)

    reloaded = IdleLogoutService(path)
    assert reloaded.minutes == 2
    assert '"other": 1' in path.read_text(encoding="utf-8")  # inne ustawienia stacji zostają


def test_invalid_file_falls_back_to_default(tmp_path):
    path = tmp_path / "station.json"
    path.write_text('{"idleLogoutMinutes": 3}', encoding="utf-8")
    assert IdleLogoutService(path).minutes == DEFAULT_IDLE_MINUTES
    path.write_text("nie json", encoding="utf-8")
    assert IdleLogoutService(path).minutes == DEFAULT_IDLE_MINUTES
