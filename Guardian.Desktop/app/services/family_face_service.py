from __future__ import annotations

from typing import Callable

from app.api.connection import ApiConnection
from app.models.person import Person, PersonKind
from app.models.user import Member
from app.services.auth_service import ApiAuthService, AuthError, api_call
from app.services.face_service import FaceService


class FamilyFaceService:
    """Profile twarzy w API (osoby bez konta i domownicy z kontem) — wymaga połączenia i roli administratora.

    Zdjęcia dodaje się lokalnie przez `FaceService` (działa offline), a wysyła je synchronizacja w tle.
    """

    def __init__(self, connection: ApiConnection, auth: ApiAuthService, faces: FaceService,
                 on_change: Callable[[], None] | None = None):
        self.connection = connection
        self.auth = auth
        self.faces = faces
        self.on_change = on_change  # np. natychmiastowa synchronizacja twarzy

    def create_family_person(self, name: str) -> Person:
        """Osoba bez konta (np. dziecko, babcia)."""
        user = self.auth.require_admin()
        name = (name or "").strip()
        if not name:
            raise AuthError("Podaj imię osoby.")
        identity = api_call(lambda: self.connection.session.create_face_identity(user.family_id, display_name=name))
        return self._store(identity.id, identity.display_name, PersonKind.FAMILY, None)

    def create_member_person(self, member: Member) -> Person:
        """Profil domownika z kontem (zgodę rejestruje administrator). Istniejący profil jest zwracany."""
        user = self.auth.require_admin()
        identity = api_call(lambda: self.connection.session.create_face_identity(user.family_id, user_id=member.user_id))
        return self._store(identity.id, identity.display_name, PersonKind.USER, member.user_id)

    def delete_person(self, person: Person) -> None:
        user = self.auth.require_admin()
        if person.remote_id is not None:
            if person.kind is PersonKind.USER:
                raise AuthError("Profil domownika z kontem usuwa jego właściciel (aplikacja mobilna).")
            api_call(lambda: self.connection.session.delete_face_identity(user.family_id, person.remote_id))
        self.faces.delete_person(person.id)
        self._changed()

    def _store(self, remote_id: str, name: str, kind: PersonKind, remote_user_id: str | None) -> Person:
        person = self.faces.upsert_remote_person(remote_id, name, kind, remote_user_id)
        self._changed()
        return person

    def _changed(self) -> None:
        if self.on_change is not None:
            self.on_change()
