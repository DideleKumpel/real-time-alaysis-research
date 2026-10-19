from __future__ import annotations

from datetime import datetime
from typing import Iterable, Protocol

import numpy as np

from app.models.person import FaceSample, Person, PersonKind, SampleStatus
from app.repositories.database import Database


class FaceRepository(Protocol):
    def list_persons(self) -> list[Person]: ...
    def get_person(self, person_id: int) -> Person | None: ...
    def get_person_by_remote_id(self, remote_id: str) -> Person | None: ...
    def add_person(self, person: Person) -> Person: ...
    def update_person(self, person: Person) -> None: ...
    def delete_person(self, person_id: int) -> None: ...
    def remote_ids_for_names(self, names: Iterable[str]) -> list[str]: ...
    def list_samples(self, person_id: int) -> list[FaceSample]: ...
    def get_sample(self, sample_id: int) -> FaceSample | None: ...
    def get_sample_by_remote_id(self, remote_id: str) -> FaceSample | None: ...
    def add_sample(self, sample: FaceSample) -> FaceSample: ...
    def update_sample(self, sample: FaceSample) -> None: ...
    def delete_sample(self, sample_id: int) -> None: ...
    def list_samples_to_upload(self) -> list[FaceSample]: ...
    def list_samples_by_status(self, status: SampleStatus) -> list[FaceSample]: ...
    def save_embeddings(self, sample_id: int, model: str, embeddings: Iterable[tuple[str, np.ndarray]]) -> None: ...
    def replace_embeddings(self, sample_id: int, model: str, embeddings: Iterable[tuple[str, np.ndarray]]) -> None: ...
    def get_embeddings(self, sample_id: int, model: str) -> list[tuple[str, np.ndarray]]: ...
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
            remote_id=row["remote_id"],
            kind=PersonKind(row["kind"]),
            remote_user_id=row["remote_user_id"],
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
            remote_id=row["remote_id"],
            status=SampleStatus(row["status"]),
            rejection_reason=row["rejection_reason"],
            synced=bool(row["synced"]),
        )

    # liczone są tylko zdjęcia przyjęte — to one biorą udział w rozpoznawaniu
    _PERSON_SELECT = """
        SELECT p.id, p.name, p.remote_id, p.kind, p.remote_user_id, p.created_at,
               COUNT(s.id) AS sample_count
        FROM persons p LEFT JOIN face_samples s ON s.person_id = p.id AND s.status = 'accepted'
    """

    # --- osoby ---------------------------------------------------------------------

    def list_persons(self) -> list[Person]:
        rows = self.db.query(self._PERSON_SELECT + " GROUP BY p.id ORDER BY p.name COLLATE NOCASE")
        return [self._person(row) for row in rows]

    def get_person(self, person_id: int) -> Person | None:
        row = self.db.query_one(self._PERSON_SELECT + " WHERE p.id = ? GROUP BY p.id", (person_id,))
        return self._person(row) if row else None

    def get_person_by_remote_id(self, remote_id: str) -> Person | None:
        row = self.db.query_one(self._PERSON_SELECT + " WHERE p.remote_id = ? GROUP BY p.id", (remote_id,))
        return self._person(row) if row else None

    def add_person(self, person: Person) -> Person:
        cursor = self.db.execute(
            "INSERT INTO persons (name, remote_id, kind, remote_user_id, created_at) VALUES (?, ?, ?, ?, ?)",
            (person.name, person.remote_id, person.kind.value, person.remote_user_id, person.created_at.isoformat()),
        )
        person.id = cursor.lastrowid
        return person

    def update_person(self, person: Person) -> None:
        self.db.execute(
            "UPDATE persons SET name = ?, remote_id = ?, kind = ?, remote_user_id = ? WHERE id = ?",
            (person.name, person.remote_id, person.kind.value, person.remote_user_id, person.id),
        )

    def delete_person(self, person_id: int) -> None:
        self.db.execute("DELETE FROM persons WHERE id = ?", (person_id,))

    def remote_ids_for_names(self, names: Iterable[str]) -> list[str]:
        names = list(names)
        if not names:
            return []
        placeholders = ",".join("?" * len(names))
        rows = self.db.query(
            f"SELECT DISTINCT remote_id FROM persons WHERE remote_id IS NOT NULL AND name IN ({placeholders})", tuple(names)
        )
        return [row["remote_id"] for row in rows]

    # --- zdjęcia -------------------------------------------------------------------

    def list_samples(self, person_id: int) -> list[FaceSample]:
        rows = self.db.query("SELECT * FROM face_samples WHERE person_id = ? ORDER BY created_at", (person_id,))
        return [self._sample(row) for row in rows]

    def get_sample(self, sample_id: int) -> FaceSample | None:
        row = self.db.query_one("SELECT * FROM face_samples WHERE id = ?", (sample_id,))
        return self._sample(row) if row else None

    def get_sample_by_remote_id(self, remote_id: str) -> FaceSample | None:
        row = self.db.query_one("SELECT * FROM face_samples WHERE remote_id = ?", (remote_id,))
        return self._sample(row) if row else None

    def add_sample(self, sample: FaceSample) -> FaceSample:
        cursor = self.db.execute(
            """INSERT INTO face_samples (person_id, image_path, source, created_at, remote_id, status, rejection_reason, synced)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (sample.person_id, sample.image_path, sample.source, sample.created_at.isoformat(), sample.remote_id,
             sample.status.value, sample.rejection_reason, int(sample.synced)),
        )
        sample.id = cursor.lastrowid
        return sample

    def update_sample(self, sample: FaceSample) -> None:
        self.db.execute(
            """UPDATE face_samples SET person_id = ?, image_path = ?, remote_id = ?, status = ?, rejection_reason = ?, synced = ?
               WHERE id = ?""",
            (sample.person_id, sample.image_path, sample.remote_id, sample.status.value, sample.rejection_reason,
             int(sample.synced), sample.id),
        )

    def delete_sample(self, sample_id: int) -> None:
        self.db.execute("DELETE FROM face_samples WHERE id = ?", (sample_id,))

    def list_samples_to_upload(self) -> list[FaceSample]:
        """Przyjęte zdjęcia z plikiem, których API jeszcze nie zna, należące do osób powiązanych z API."""
        rows = self.db.query(
            """SELECT s.* FROM face_samples s JOIN persons p ON p.id = s.person_id
               WHERE s.synced = 0 AND s.status = 'accepted' AND s.image_path IS NOT NULL AND p.remote_id IS NOT NULL
               ORDER BY s.created_at"""
        )
        return [self._sample(row) for row in rows]

    def list_samples_by_status(self, status: SampleStatus) -> list[FaceSample]:
        rows = self.db.query("SELECT * FROM face_samples WHERE status = ? ORDER BY created_at", (status.value,))
        return [self._sample(row) for row in rows]

    # --- embeddingi ------------------------------------------------------------------

    def save_embeddings(self, sample_id: int, model: str, embeddings: Iterable[tuple[str, np.ndarray]]) -> None:
        self.db.executemany(
            "INSERT OR REPLACE INTO face_embeddings (sample_id, model, variant, embedding) VALUES (?, ?, ?, ?)",
            [(sample_id, model, variant, np.asarray(vector, dtype=np.float32).tobytes()) for variant, vector in embeddings],
        )

    def replace_embeddings(self, sample_id: int, model: str, embeddings: Iterable[tuple[str, np.ndarray]]) -> None:
        """Embeddingi modelu dokładnie takie jak w API (usunięte warianty znikają)."""
        statements = [("DELETE FROM face_embeddings WHERE sample_id = ? AND model = ?", (sample_id, model))]
        statements += [
            ("INSERT INTO face_embeddings (sample_id, model, variant, embedding) VALUES (?, ?, ?, ?)",
             (sample_id, model, variant, np.asarray(vector, dtype=np.float32).tobytes()))
            for variant, vector in embeddings
        ]
        self.db.transaction(statements)

    def get_embeddings(self, sample_id: int, model: str) -> list[tuple[str, np.ndarray]]:
        rows = self.db.query(
            "SELECT variant, embedding FROM face_embeddings WHERE sample_id = ? AND model = ? ORDER BY variant",
            (sample_id, model),
        )
        return [(row["variant"], np.frombuffer(row["embedding"], dtype=np.float32)) for row in rows]

    def samples_needing_embeddings(self, model: str, expected_variants: int) -> list[FaceSample]:
        """Przyjęte zdjęcia, które dla danego modelu mają mniej embeddingów niż oczekiwana liczba wariantów."""
        rows = self.db.query(
            """SELECT s.* FROM face_samples s
               WHERE s.status = 'accepted'
                 AND (SELECT COUNT(*) FROM face_embeddings e WHERE e.sample_id = s.id AND e.model = ?) < ?""",
            (model, expected_variants),
        )
        return [self._sample(row) for row in rows]

    def embeddings_by_person(self, model: str, variants: set[str] | None = None) -> dict[str, np.ndarray]:
        rows = self.db.query(
            """SELECT p.name, e.variant, e.embedding FROM face_embeddings e
               JOIN face_samples s ON s.id = e.sample_id AND s.status = 'accepted'
               JOIN persons p ON p.id = s.person_id
               WHERE e.model = ? ORDER BY p.id""",
            (model,),
        )
        grouped: dict[str, list[np.ndarray]] = {}
        for row in rows:
            if variants is None or row["variant"] in variants:
                grouped.setdefault(row["name"], []).append(np.frombuffer(row["embedding"], dtype=np.float32))
        return {name: np.vstack(vectors) for name, vectors in grouped.items()}
