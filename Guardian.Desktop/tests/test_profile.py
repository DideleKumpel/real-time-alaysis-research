"""Profil na desktopie: imię i nazwisko, zmiana e-maila (loginu) i hasła przez Guardian.API."""

import json
from types import SimpleNamespace as NS

import pytest
import respx

from app.api.client import ApiClient
from app.api.session import UserSession
from app.services.auth_service import ApiAuthService, AuthError
from app.services.profile_service import ProfileService
from test_api_client import BASE, ME, problem, tokens


@pytest.fixture
def env():
    with respx.mock(base_url=BASE + "/api/v1") as api:
        api.post("/auth/login").respond(json=tokens("A"))
        me = api.get("/me").respond(json=ME)
        session = UserSession(ApiClient(BASE))
        connection = NS(session=session, credentials=NS(family_id="f1", family_name="Dom"))
        auth = ApiAuthService(connection)
        auth.login("d@example.com", "Password123!")
        yield NS(api=api, auth=auth, profile=ProfileService(connection, auth), me=me)


def test_update_name_and_email_update_current_user(env):
    env.api.patch("/me").respond(json={"id": "u1", "email": "d@example.com", "firstName": "Jan", "lastName": "Nowak"})
    email = env.api.post("/me/email").respond(json={"id": "u1", "email": "nowy@example.com", "firstName": "Jan", "lastName": "Nowak"})

    env.profile.update_name(" Jan ", "Nowak")
    env.profile.change_email("Nowy@Example.com", "Password123!")

    user = env.auth.current_user
    assert (user.full_name, user.email) == ("Jan Nowak", "nowy@example.com")
    assert json.loads(email.calls.last.request.content) == {"email": "Nowy@Example.com", "password": "Password123!"}


def test_email_taken_and_validation_messages(env):
    env.api.post("/me/email").mock(return_value=problem(409, "email_taken"))
    with pytest.raises(AuthError, match="już istnieje"):
        env.profile.change_email("zajety@example.com", "Password123!")
    with pytest.raises(AuthError):
        env.profile.change_email("bez-malpy", "Password123!")
    with pytest.raises(AuthError):
        env.profile.update_name("", "Nowak")
    assert env.auth.current_user.email == "d@example.com"


def test_change_password_logs_in_again_with_new_password(env):
    change = env.api.post("/me/password").respond(204)
    login = env.api.routes[0]

    with pytest.raises(AuthError, match="nie są takie same"):
        env.profile.change_password("Password123!", "NoweHaslo1!", "Inne123!")
    with pytest.raises(AuthError, match="co najmniej 8"):
        env.profile.change_password("Password123!", "krótkie", "krótkie")
    assert change.call_count == 0

    env.profile.change_password("Password123!", "NoweHaslo1!", "NoweHaslo1!")

    assert json.loads(change.calls.last.request.content) == {"currentPassword": "Password123!", "newPassword": "NoweHaslo1!"}
    assert json.loads(login.calls.last.request.content) == {"email": "d@example.com", "password": "NoweHaslo1!"}
    assert env.auth.current_user is not None  # nadal zalogowany (nowe tokeny)


def test_register_pending_and_login_on_unconfirmed_account():
    """Serwer z wymaganą aktywacją: rejestracja zwraca 202, logowanie przed kliknięciem linku — 403."""
    from app.api.errors import ConfirmationRequired
    from app.services.auth_service import EmailNotConfirmed

    with respx.mock(base_url=BASE + "/api/v1") as api:
        api.post("/auth/register").respond(202, json={"email": "ewa@example.com", "confirmationRequired": True})
        api.post("/auth/login").mock(return_value=problem(403, "email_not_confirmed"))
        forgot = api.post("/auth/forgot-password").respond(204)
        resend = api.post("/auth/resend-confirmation").respond(204)
        session = UserSession(ApiClient(BASE))
        auth = ApiAuthService(NS(session=session, credentials=NS(family_id="f1", family_name="Dom")))

        with pytest.raises(ConfirmationRequired) as pending:
            session.register("Ewa@Example.com", "Password123!", "Ewa", "Nowak")
        assert pending.value.email == "ewa@example.com" and not session.is_authenticated

        with pytest.raises(EmailNotConfirmed, match="nie zostało aktywowane"):
            auth.login("ewa@example.com", "Password123!")
        auth.resend_confirmation("ewa@example.com")
        auth.forgot_password(" ewa@example.com ")
        with pytest.raises(AuthError):
            auth.forgot_password("")

        assert json.loads(resend.calls.last.request.content) == {"email": "ewa@example.com"}
        assert json.loads(forgot.calls.last.request.content) == {"email": "ewa@example.com"}
