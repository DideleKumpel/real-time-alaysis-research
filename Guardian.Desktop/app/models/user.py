"""Konta pochodzą z Guardian.API — desktop nie przechowuje haseł ani kont lokalnie."""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class UserRole(str, Enum):
    """Rola w rodzinie (wartości jak w API)."""

    OWNER = "Owner"    # właściciel rodziny
    ADMIN = "Admin"    # zarządza kamerami, domownikami i twarzami
    MEMBER = "Member"  # dostaje alerty, przegląda zdarzenia

    @property
    def label(self) -> str:
        return {"Owner": "Właściciel", "Admin": "Administrator", "Member": "Członek rodziny"}[self.value]

    @property
    def is_admin(self) -> bool:
        return self is not UserRole.MEMBER


@dataclass
class User:
    """Zalogowany użytkownik i jego rola w rodzinie tej stacji."""

    id: str
    email: str
    first_name: str
    last_name: str
    role: UserRole
    family_id: str

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}".strip()

    @property
    def is_admin(self) -> bool:
        return self.role.is_admin


@dataclass
class Member:
    user_id: str
    email: str
    first_name: str
    last_name: str
    role: UserRole
    joined_at: datetime | None = None
    notifications_enabled: bool = True
    has_face_profile: bool = False
    email_confirmed: bool = True  # False — domownik nie kliknął jeszcze linku aktywacyjnego

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}".strip()


@dataclass
class Invitation:
    id: str
    code: str
    role: UserRole
    email: str | None
    expires_at: datetime | None
