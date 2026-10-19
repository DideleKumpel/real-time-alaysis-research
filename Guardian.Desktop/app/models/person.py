from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Person:
    """Znana osoba (domownik), której twarz ma być ignorowana przez system."""

    id: int | None
    name: str
    user_id: int | None = None  # powiązane konto użytkownika (opcjonalnie)
    created_at: datetime = field(default_factory=datetime.now)
    sample_count: int = 0


@dataclass
class FaceSample:
    """Pojedyncze zdjęcie twarzy osoby. Embeddingi (per model i wariant) są w osobnej tabeli."""

    id: int | None
    person_id: int
    image_path: str | None = None
    source: str = "camera"  # camera | file | legacy
    created_at: datetime = field(default_factory=datetime.now)
