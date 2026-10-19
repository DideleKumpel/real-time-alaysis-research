from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class UserRole(str, Enum):
    ADMIN = "admin"    # zarządza kamerami i rodziną
    MEMBER = "member"  # członek rodziny — dostaje alerty, przegląda zdarzenia

    @property
    def label(self) -> str:
        return {"admin": "Administrator", "member": "Członek rodziny"}[self.value]


@dataclass
class User:
    id: int | None
    login: str
    email: str
    first_name: str
    last_name: str
    role: UserRole = UserRole.MEMBER
    is_active: bool = True
    created_at: datetime = field(default_factory=datetime.now)
    password_hash: str = field(default="", repr=False)

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}".strip()

    @property
    def is_admin(self) -> bool:
        return self.role is UserRole.ADMIN
