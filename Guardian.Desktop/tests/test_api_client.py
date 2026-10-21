"""Klient API: tokeny, odświeżanie przy 401, mapowanie błędów, UUID v7, poświadczenia stacji."""

import json
import time
import uuid

import httpx
import pytest
import respx

from app.api.client import ApiClient
from app.api.credentials import CredentialStore, DeviceCredentials
from app.api.device import DeviceApi
from app.api.errors import ApiError, ApiUnavailable, DeviceRevoked, describe
from app.api.session import SessionExpired, UserSession
from app.utils.ids import uuid7

BASE = "http://api.test"
ME = {"id": "u1", "email": "d@example.com", "firstName": "Dawid", "lastName": "M.",
      "families": [{"id": "f1", "name": "Dom", "role": "Owner"}]}


def tokens(suffix: str) -> dict:
    return {"accessToken": f"access-{suffix}", "accessTokenExpiresAt": "2026-10-19T21:37:00Z",
            "refreshToken": f"refresh-{suffix}", "refreshTokenExpiresAt": "2026-11-18T21:22:00Z",
            "user": {"id": "u1", "email": "d@example.com", "firstName": "Dawid", "lastName": "M."}}


def problem(status: int, code: str, title: str = "błąd", errors: dict | None = None) -> httpx.Response:
    body = {"status": status, "title": title, "code": code} | ({"errors": errors} if errors else {})
    return httpx.Response(status, json=body)


def test_uuid7_is_version_7_and_sortable():
    ids = [uuid7() for _ in range(2000)]
    assert all(u.version == 7 and u.variant == uuid.RFC_4122 for u in ids)
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    assert abs((ids[0].int >> 80) - time.time() * 1000) < 5000  # znacznik czasu w ms


@respx.mock(base_url=BASE)
def test_session_refreshes_token_on_401(respx_mock):
    respx_mock.post("/api/v1/auth/login").respond(json=tokens("A"))
    respx_mock.post("/api/v1/auth/refresh").respond(json=tokens("B"))

    def me(request):
        if request.headers["Authorization"] == "Bearer access-A":
            return problem(401, "unauthorized")  # access token wygasł
        return httpx.Response(200, json=ME)

    respx_mock.get("/api/v1/me").mock(side_effect=me)
    session = UserSession(ApiClient(BASE))

    result = session.login("d@example.com", "Password123!")

    assert result.family("f1").role.value == "Owner"
    assert respx_mock.routes[1].call_count == 1  # jedno odświeżenie
    assert session.me().id == "u1"  # kolejne wywołanie już nowym tokenem


@respx.mock(base_url=BASE)
def test_session_expires_when_refresh_rejected(respx_mock):
    respx_mock.post("/api/v1/auth/login").respond(json=tokens("A"))
    respx_mock.get("/api/v1/me").mock(side_effect=[httpx.Response(200, json=ME), problem(401, "unauthorized")])
    respx_mock.post("/api/v1/auth/refresh").mock(return_value=problem(401, "invalid_refresh_token"))
    session = UserSession(ApiClient(BASE))
    session.login("d@example.com", "Password123!")

    with pytest.raises(SessionExpired):
        session.me()
    assert not session.is_authenticated


@respx.mock(base_url=BASE)
def test_device_key_rejected_raises_device_revoked(respx_mock):
    route = respx_mock.put("/api/v1/devices/me/heartbeat").mock(return_value=problem(401, "invalid_device_key"))

    with pytest.raises(DeviceRevoked):
        DeviceApi(ApiClient(BASE), "gdk_key").heartbeat("2.0.0")
    assert route.calls.last.request.headers["X-Device-Key"] == "gdk_key"


@respx.mock(base_url=BASE)
def test_server_down_or_5xx_is_unavailable(respx_mock):
    respx_mock.get("/health").mock(side_effect=httpx.ConnectError("refused"))
    respx_mock.get("/api/v1/me").respond(503)
    client = ApiClient(BASE)

    with pytest.raises(ApiUnavailable):
        client.health()
    with pytest.raises(ApiUnavailable):
        client.request("GET", "/me")


@respx.mock(base_url=BASE)
def test_https_redirect_reported_clearly(respx_mock):
    respx_mock.get("/health").respond(307, headers={"Location": "https://localhost:7000/health"})

    with pytest.raises(ApiError) as error:
        ApiClient(BASE).health()

    assert error.value.code == "redirect" and "https://localhost:7000/health" in describe(error.value)


@respx.mock(base_url=BASE)
def test_problem_details_mapped_to_api_error(respx_mock):
    respx_mock.post("/api/v1/auth/register").mock(
        return_value=problem(400, "validation_failed", "Niepoprawne dane.", {"password": ["Za krótkie hasło."]}))
    respx_mock.post("/api/v1/auth/login").mock(return_value=problem(401, "invalid_credentials"))
    client = ApiClient(BASE)

    with pytest.raises(ApiError) as validation:
        client.register("x@example.com", "short", "A", "B")
    with pytest.raises(ApiError) as credentials:
        client.login("x@example.com", "bad")

    assert validation.value.code == "validation_failed" and "Za krótkie hasło." in describe(validation.value)
    assert describe(credentials.value) == "Nieprawidłowy e-mail lub hasło."
    assert "Brak połączenia" in describe(ApiUnavailable("x"))


@respx.mock(base_url=BASE)
def test_face_sync_not_modified_returns_none(respx_mock):
    route = respx_mock.get("/api/v1/devices/me/face-sync").respond(304)

    assert DeviceApi(ApiClient(BASE), "gdk_key").face_sync(7, "Facenet512") is None
    assert dict(route.calls.last.request.url.params) == {"model": "Facenet512", "version": "7"}


def test_credentials_round_trip_without_keyring(tmp_path):
    store = CredentialStore(tmp_path / "device.json", use_keyring=False)
    credentials = DeviceCredentials(BASE, "dev-1", "Salon", "f1", "Dom", "gdk_secret")

    store.save(credentials)
    assert store.load() == credentials

    store.clear()
    assert store.load() is None and not (tmp_path / "device.json").exists()


@respx.mock(base_url=BASE)
def test_incident_status_sends_note_only_when_given(respx_mock):
    respx_mock.post("/api/v1/auth/login").respond(json=tokens("A"))
    respx_mock.get("/api/v1/me").respond(json=ME)
    route = respx_mock.patch("/api/v1/incidents/i1/status").respond(json={})
    session = UserSession(ApiClient(BASE))
    session.login("d@example.com", "Password123!")

    session.set_incident_status("i1", "FalseAlarm", "kurier")
    session.set_incident_status("i1", "New")  # stare wpisy kolejki (bez notatki) nie czyszczą notatki w API

    bodies = [json.loads(call.request.content) for call in route.calls]
    assert bodies == [{"status": "FalseAlarm", "note": "kurier"}, {"status": "New"}]
