from __future__ import annotations

from typing import Mapping

import numpy as np


class FaceMatcher:
    """Porównywanie embeddingu twarzy z bazą znanych osób (odległość kosinusowa)."""

    def __init__(self, similarity_threshold: float = 0.40):
        self.similarity_threshold = similarity_threshold

    def match(self, embedding: np.ndarray, known_faces: Mapping[str, np.ndarray]) -> tuple[str | None, float | None]:
        """Zwraca (imię, odległość) najbliższej osoby albo (None, odległość) dla obcej twarzy.

        `known_faces` mapuje imię na macierz embeddingów (N, D) — lub listę wektorów.
        Gdy baza jest pusta, odległość wynosi None.
        """
        query = np.asarray(embedding, dtype=np.float32)
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            return None, None
        query = query / query_norm

        best_name: str | None = None
        best_distance: float | None = None
        for name, references in known_faces.items():
            matrix = np.asarray(references, dtype=np.float32)
            if matrix.size == 0:
                continue
            matrix = matrix.reshape(-1, query.shape[0])
            norms = np.linalg.norm(matrix, axis=1)
            valid = norms > 0
            if not np.any(valid):
                continue
            distances = 1.0 - (matrix[valid] @ query) / norms[valid]
            distance = float(distances.min())
            if best_distance is None or distance < best_distance:
                best_name, best_distance = name, distance

        if best_distance is None or best_distance > self.similarity_threshold:
            return None, best_distance
        return best_name, best_distance
