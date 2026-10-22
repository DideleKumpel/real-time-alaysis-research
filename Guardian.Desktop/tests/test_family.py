"""Ustawienia rodziny na desktopie: nazwa rodziny, nazwy stacji, odłączanie stacji i usunięcie rodziny."""

import json
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import respx

from app.api.client import ApiClient
from app.api.credentials import DeviceCredentials
from app.api.session import UserSession
from app.models.user import UserRole
from app.services.auth_service import ApiAuthService, AuthError
from app.services.family_service import FamilyService
from test_api_client import BASE, ME, problem, tokens

FAMILY = {"id": "f1", "name": "Dom", "role": "Owner", "membersCount": 3, "devicesCount": 2, "faceDataVersion": 5,
          "createdAt": "2026-10-01T10:00:00Z"}


def device(device_id: str, name: str, revoked: bool = False, online: bool = True) -> dict:
    return {"id": device_id, "name": name, "lastSeenAt": "2026-10-22T08:00:00Z", "appVersion": "1.0.0",
            "revokedAt": "2026-10-20T08:00:00Z" if revoked else None, "isOnline": online, "createdAt": "2026-10-01T10:00:00Z"}


class FakeConnection:
    def __init__(self, session):
        self.session = session
        self.credentials = DeviceCredentials(base_url=BASE, device_id="d1", device_name="PC", family_id="f1",
                                             family_name="Dom", api_key="key")
        self.saved: list[DeviceCredentials] = []

    def save_credentials(self, credentials):
        self.saved.append(credentials)
        self.credentials = credentials


@pytest.fixture
def env():
    with respx.mock(base_url=BASE + "/api/v1") as api:
        api.post("/auth/login").respond(json=tokens("A"))
        api.get("/me").respond(json=ME)
        connection = FakeConnection(UserSession(ApiClient(BASE)))
        auth = ApiAuthService(connection)
        auth.login("d@example.com", "Password123!")
        yield NS(api=api, auth=auth, connection=connection, family=FamilyService(connection, auth))


def test_load_sorts_this_station_first_and_picks_up_remote_renames(env):
    env.api.get("/families/f1").respond(json=FAMILY | {"name": "Dom Nowaków"})
    env.api.get("/families/f1/devices").respond(json=[device("d3", "Stary", revoked=True), device("d2", "Garaż"),
                                                      device("d1", "PC salon")])

    overview = env.family.load()

    assert [d.id for d in overview.devices] == ["d1", "d2", "d3"]
    assert overview.devices[2].is_revoked and overview.family.members_count == 3
    # Zmiany wprowadzone z innej stacji trafiają do lokalnych poświadczeń (ekran logowania, panel).
    assert (env.connection.credentials.family_name, env.connection.credentials.device_name) == ("Dom Nowaków", "PC salon")
    assert env.connection.credentials.api_key == "key"


def test_rename_family_and_this_station_update_credentials(env):
    family = env.api.patch("/families/f1").respond(json={"id": "f1", "name": "Dom Nowaków", "role": "Owner"})
    station = env.api.patch("/families/f1/devices/d1").respond(json=device("d1", "Salon"))
    other = env.api.patch("/families/f1/devices/d2").respond(json=device("d2", "Garaż 2"))

    assert env.family.rename_family("  Dom Nowaków ") == "Dom Nowaków"
    env.family.rename_device("d1", "Salon")
    env.family.rename_device("d2", "Garaż 2")

    assert json.loads(family.calls.last.request.content) == {"name": "Dom Nowaków"}
    assert station.called and other.called
    assert (env.connection.credentials.family_name, env.connection.credentials.device_name) == ("Dom Nowaków", "Salon")
    assert len(env.connection.saved) == 2  # inna stacja nie zmienia poświadczeń tej


def test_validation_and_permissions(env):
    with pytest.raises(AuthError, match="Podaj nazwę rodziny"):
        env.family.rename_family("   ")
    with pytest.raises(AuthError, match="najwyżej 100"):
        env.family.rename_device("d2", "x" * 101)
    with pytest.raises(AuthError, match="na której jesteś zalogowany"):
        env.family.revoke_device("d1")

    env.auth.current_user = replace(env.auth.current_user, role=UserRole.MEMBER)
    with pytest.raises(AuthError, match="administratora"):
        env.family.load()

    env.auth.current_user = replace(env.auth.current_user, role=UserRole.ADMIN)
    with pytest.raises(AuthError, match="właściciel"):
        env.family.delete_family("Dom")


def test_revoke_other_station(env):
    revoke = env.api.delete("/families/f1/devices/d2").respond(204)
    env.family.revoke_device("d2")
    assert revoke.called


def test_delete_family_requires_typed_name(env):
    delete = env.api.delete("/families/f1").respond(204)

    with pytest.raises(AuthError, match="nie zgadza się"):
        env.family.delete_family("dom")
    assert not delete.called

    env.family.delete_family(" Dom ")
    assert delete.called


def test_api_errors_are_readable(env):
    env.api.patch("/families/f1").mock(return_value=problem(403, "forbidden"))
    with pytest.raises(AuthError):
        env.family.rename_family("Dom 2")
    assert env.connection.credentials.family_name == "Dom"
