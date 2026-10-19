from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class PersonKind(str, Enum):
    FAMILY = "family"  # osoba bez konta (profil rodzinny w API)
    USER = "user"      # członek rodziny z kontem (profil użytkownika w API)


class SampleStatus(str, Enum):
    ACCEPTED = "accepted"  # ma embeddingi, bierze udział w rozpoznawaniu
    PENDING = "pending"    # dodane np. z telefonu, czeka na przetworzenie przez stację
    REJECTED = "rejected"  # stacja nie znalazła twarzy

    @property
    def label(self) -> str:
        return {"accepted": "przyjęte", "pending": "oczekuje", "rejected": "odrzucone"}[self.value]


@dataclass
class Person:
    """Znana osoba (domownik), której twarz ma być ignorowana przez system.

    Źródłem prawdy jest API (`remote_id` = id profilu twarzy); lokalnie przechowywany jest cache.
    """

    id: int | None
    name: str
    remote_id: str | None = None
    kind: PersonKind = PersonKind.FAMILY
    remote_user_id: str | None = None
    created_at: datetime = field(default_factory=datetime.now)
    sample_count: int = 0


@dataclass
class FaceSample:
    """Pojedyncze zdjęcie twarzy osoby. Embeddingi (per model i wariant) są w osobnej tabeli."""

    id: int | None
    person_id: int
    image_path: str | None = None
    source: str = "camera"  # camera | file | legacy | api
    created_at: datetime = field(default_factory=datetime.now)
    remote_id: str | None = None   # UUID v7 nadany lokalnie albo id zdjęcia z API
    status: SampleStatus = SampleStatus.ACCEPTED
    rejection_reason: str | None = None
    synced: bool = False           # czy API zna to zdjęcie
