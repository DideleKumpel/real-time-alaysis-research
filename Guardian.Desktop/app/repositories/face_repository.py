from __future__ import annotations

from datetime import datetime
from typing import Iterable, Protocol

import numpy as np

from app.models.person import FaceSample, Person
from app.repositories.database import Database


class FaceRepository(Protocol):
    def list_persons(self) -> list[Person]: ...
    def get_person(self, person_id: int) -> Person | None: ...
    def get_person_by_name(self, name: str) -> Person | None: ...
    def add_person(self, person: Person) -> Person: ...
    def delete_person(self, person_id: int) -> None: ...
    def list_samples(self, person_id: int) -> list[FaceSample]: ...
    def get_sample(self, sample_id: int) -> FaceSample | None: ...
    def add_sample(self, sample: FaceSample) -> FaceSample: ...
    def delete_sample(self, sample_id: int) -> None: ...
    def save_embeddings(self, sample_id: int, model: str, embeddings: Iterable[tuple[str, np.ndarray]]) -> None: ...
    def samples_needing_embeddings(self, model: str, expected_variants: int) -> list[FaceSample]: ...
    def embeddings_by_person(self, model: str, variants: set[str] | None = None) -> dict[str, np.ndarray]: ...


class SqliteFaceRepository:
    def __init__(self, database: Database):
        self.db = database

    @staticmethod
    def _person(row) -> Person:
        return Person(
            id=row["id"],
            name=row["name"],
            user_id=row["user_id"],
            created_at=datetime.fromisoformat(row["created_at"]),
            sample_count=row["sample_count"],
        )

    @staticmethod
    def _sample(row) -> FaceSample:
        return FaceSample(
            id=row["id"],
            person_id=row["person_id"],
            image_path=row["image_path"],
            source=row["source"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    _PERSON_SELECT = """
        SELECT p.id, p.name, p.user_id, p.created_at, COUNT(s.id) AS sample_count
        FROM persons p LEFT JOIN face_samples s ON s.person_id = p.id
    """

    def list_persons(self) -> list[Person]:
        rows = self.db.query(self._PERSON_SELECT + " GROUP BY p.id ORDER BY p.name COLLATE NOCASE")
        return [self._person(row) for row in rows]

    def get_person(self, person_id: int) -> Person | None:
        row = self.db.query_one(self._PERSON_SELECT + " WHERE p.id = ? GROUP BY p.id", (person_id,))
        return self._person(row) if row else None

    def get_person_by_name(self, name: str) -> Person | None:
        row = self.db.query_one(self._PERSON_SELECT + " WHERE p.name = ? GROUP BY p.id", (name,))
        return self._person(row) if row else None

    def add_person(self, person: Person) -> Person:
        cursor = self.db.execute(
            "INSERT INTO persons (name, user_id, created_at) VALUES (?, ?, ?)",
            (person.name, person.user_id, person.created_at.isoformat()),
        )
        person.id = cursor.lastrowid
        return person

    def delete_person(self, person_id: int) -> None:
        self.db.execute("DELETE FROM persons WHERE id = ?", (person_id,))

    def list_samples(self, person_id: int) -> list[FaceSample]:
        rows = self.db.query("SELECT * FROM face_samples WHERE person_id = ? ORDER BY created_at", (person_id,))
        return [self._sample(row) for row in rows]

    def get_sample(self, sample_id: int) -> FaceSample | None:
        row = self.db.query_one("SELECT * FROM face_samples WHERE id = ?", (sample_id,))
        return self._sample(row) if row else None

    def add_sample(self, sample: FaceSample) -> FaceSample:
        cursor = self.db.execute(
            "INSERT INTO face_samples (person_id, image_path, source, created_at) VALUES (?, ?, ?, ?)",
            (sample.person_id, sample.image_path, sample.source, sample.created_at.isoformat()),
        )
        sample.id = cursor.lastrowid
        return sample

    def delete_sample(self, sample_id: int) -> None:
        self.db.execute("DELETE FROM face_samples WHERE id = ?", (sample_id,))

    def save_embeddings(self, sample_id: int, model: str, embeddings: Iterable[tuple[str, np.ndarray]]) -> None:
        self.db.executemany(
            "INSERT OR REPLACE INTO face_embeddings (sample_id, model, variant, embedding) VALUES (?, ?, ?, ?)",
            [(sample_id, model, variant, np.asarray(vector, dtype=np.float32).tobytes()) for variant, vector in embeddings],
        )

    def samples_needing_embeddings(self, model: str, expected_variants: int) -> list[FaceSample]:
        """Zdjęcia, które dla danego modelu mają mniej embeddingów niż oczekiwana liczba wariantów."""
        rows = self.db.query(
            """SELECT s.* FROM face_samples s
               WHERE (SELECT COUNT(*) FROM face_embeddings e WHERE e.sample_id = s.id AND e.model = ?) < ?""",
            (model, expected_variants),
        )
        return [self._sample(row) for row in rows]

    def embeddings_by_person(self, model: str, variants: set[str] | None = None) -> dict[str, np.ndarray]:
        rows = self.db.query(
            """SELECT p.name, e.variant, e.embedding FROM face_embeddings e
               JOIN face_samples s ON s.id = e.sample_id
               JOIN persons p ON p.id = s.person_id
               WHERE e.model = ? ORDER BY p.id""",
            (model,),
        )
        grouped: dict[str, list[np.ndarray]] = {}
        for row in rows:
            if variants is None or row["variant"] in variants:
                grouped.setdefault(row["name"], []).append(np.frombuffer(row["embedding"], dtype=np.float32))
        return {name: np.vstack(vectors) for name, vectors in grouped.items()}
