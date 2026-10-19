from __future__ import annotations

import pickle
import shutil
import threading
import uuid
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np

from ai.augmentation import AUGMENTATIONS, ORIGINAL, generate_variants
from ai.face_embedder import FaceEmbedder
from ai.types import crop_box
from ai.yolo_detector import YoloDetector
from app.models.person import FaceSample, Person
from app.repositories.face_repository import FaceRepository
from app.utils.image_utils import imread_unicode, imwrite_unicode
from core.logger import get_logger

logger = get_logger(__name__)


class FaceEnrollmentError(Exception):
    """Błąd dodawania osoby lub zdjęcia twarzy (komunikat dla użytkownika)."""


class FaceService:
    """Baza znanych twarzy: osoby, ich zdjęcia i embeddingi.

    - Embedding liczony jest tym samym modelem co w monitoringu (YOLO → wycięcie głowy → DeepFace),
      a każde zdjęcie ma osobne embeddingi dla każdego użytego modelu.
    - Przy rejestracji zapisywane są też warianty zdjęcia o obniżonej jakości (augmentacja);
      to, czy biorą udział w porównaniu, zależy od ustawienia `use_augmentation`.
    """

    def __init__(
        self,
        repository: FaceRepository,
        detector: YoloDetector,
        embedder: FaceEmbedder,
        faces_dir: str | Path,
        *,
        min_face_size: int = 60,
        face_margin: int = 10,
        use_augmentation: bool = True,
    ):
        self.repository = repository
        self.detector = detector
        self.embedder = embedder
        self.faces_dir = Path(faces_dir)
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        self.min_face_size = min_face_size
        self.face_margin = face_margin
        self._use_augmentation = use_augmentation
        self._known_faces: Mapping[str, np.ndarray] | None = None
        self._cache_lock = threading.Lock()

    # --- baza dla pipeline'u ----------------------------------------------------

    @property
    def use_augmentation(self) -> bool:
        return self._use_augmentation

    @use_augmentation.setter
    def use_augmentation(self, value: bool) -> None:
        self._use_augmentation = value
        self._invalidate()

    def known_faces(self) -> Mapping[str, np.ndarray]:
        """Migawka embeddingów bieżącego modelu (cache odświeżany po każdej zmianie)."""
        with self._cache_lock:
            if self._known_faces is None:
                variants = None if self._use_augmentation else {ORIGINAL}
                self._known_faces = self.repository.embeddings_by_person(self.embedder.model_name, variants)
            return self._known_faces

    def invalidate_cache(self) -> None:
        self._invalidate()

    def _invalidate(self) -> None:
        with self._cache_lock:
            self._known_faces = None

    def ensure_embeddings(self, progress: Callable[[int, int], None] | None = None) -> tuple[int, int]:
        """Liczy brakujące embeddingi bieżącego modelu (po zmianie modelu lub dla starych zdjęć bez wariantów).

        Zwraca (przeliczone, pominięte) — pomijane są zdjęcia bez pliku (import z prototypu).
        """
        model = self.embedder.model_name
        missing = self.repository.samples_needing_embeddings(model, len(AUGMENTATIONS) + 1)
        done = skipped = 0
        for index, sample in enumerate(missing, start=1):
            image = imread_unicode(sample.image_path) if sample.image_path else None
            if image is None:
                skipped += 1
            else:
                self.repository.save_embeddings(sample.id, model, self._embed_variants(image))
                done += 1
            if progress:
                progress(index, len(missing))

        if done:
            logger.info("Przeliczono embeddingi (%s): %d zdjęć, pominięto %d", model, done, skipped)
            self._invalidate()
        return done, skipped

    # --- osoby --------------------------------------------------------------------

    def list_persons(self) -> list[Person]:
        return self.repository.list_persons()

    def get_person(self, person_id: int) -> Person | None:
        return self.repository.get_person(person_id)

    def create_person(self, name: str, user_id: int | None = None) -> Person:
        name = (name or "").strip()
        if not name:
            raise FaceEnrollmentError("Podaj imię osoby.")
        if self.repository.get_person_by_name(name) is not None:
            raise FaceEnrollmentError(f"Osoba „{name}” już istnieje.")
        return self.repository.add_person(Person(id=None, name=name, user_id=user_id))

    def delete_person(self, person_id: int) -> None:
        self.repository.delete_person(person_id)
        shutil.rmtree(self.faces_dir / f"person_{person_id}", ignore_errors=True)
        self._invalidate()

    # --- zdjęcia twarzy -----------------------------------------------------------

    def list_samples(self, person_id: int) -> list[FaceSample]:
        return self.repository.list_samples(person_id)

    def delete_sample(self, sample_id: int) -> None:
        sample = self.repository.get_sample(sample_id)
        if sample is None:
            return
        if sample.image_path:
            Path(sample.image_path).unlink(missing_ok=True)
        self.repository.delete_sample(sample_id)
        self._invalidate()

    def _embed_variants(self, face_bgr: np.ndarray) -> list[tuple[str, np.ndarray]]:
        """Embeddingi oryginału i wszystkich wariantów (zapisywane zawsze — przełącznik decyduje o użyciu)."""
        embeddings = []
        for variant, image in generate_variants(face_bgr, augment=True):
            vector = self.embedder.embed(image)
            if vector is not None:
                embeddings.append((variant, vector))
        return embeddings

    def add_sample_from_frame(self, person_id: int, frame: np.ndarray, source: str = "camera") -> FaceSample:
        if not (self.detector.is_loaded and self.embedder.is_loaded):
            raise FaceEnrollmentError("Modele AI jeszcze się ładują — spróbuj za chwilę.")
        if self.repository.get_person(person_id) is None:
            raise FaceEnrollmentError("Wybrana osoba nie istnieje.")

        _, heads = self.detector.detect(frame)
        if not heads:
            raise FaceEnrollmentError("Nie wykryto twarzy na obrazie.")

        crop = crop_box(frame, heads[0].box, self.face_margin)  # największa twarz
        if crop.size == 0 or min(crop.shape[:2]) < self.min_face_size:
            raise FaceEnrollmentError("Twarz jest za mała — podejdź bliżej kamery.")

        embeddings = self._embed_variants(crop)
        if not any(variant == ORIGINAL for variant, _ in embeddings):
            raise FaceEnrollmentError("Nie udało się wyznaczyć cech twarzy.")

        image_path = self.faces_dir / f"person_{person_id}" / f"{uuid.uuid4().hex[:12]}.jpg"
        imwrite_unicode(image_path, crop)

        sample = self.repository.add_sample(FaceSample(id=None, person_id=person_id, image_path=str(image_path), source=source))
        self.repository.save_embeddings(sample.id, self.embedder.model_name, embeddings)
        self._invalidate()
        logger.info("Dodano zdjęcie twarzy dla osoby #%s (%s, %d wariantów)", person_id, source, len(embeddings))
        return sample

    def add_samples_from_files(self, person_id: int, paths: Iterable[str | Path]) -> tuple[int, list[str]]:
        """Zwraca (liczba dodanych, lista błędów)."""
        added, errors = 0, []
        for path in paths:
            image = imread_unicode(path)
            if image is None:
                errors.append(f"{Path(path).name}: nie można wczytać obrazu")
                continue
            try:
                self.add_sample_from_frame(person_id, image, source="file")
                added += 1
            except FaceEnrollmentError as exc:
                errors.append(f"{Path(path).name}: {exc}")
        return added, errors

    # --- migracja ze starego prototypu ---------------------------------------------

    def import_legacy_pickle(self, path: str | Path) -> int:
        """Importuje bazę z prototypu (pickle: imię -> lista embeddingów Facenet). Zwraca liczbę próbek."""
        with open(path, "rb") as file:
            records: dict[str, list] = pickle.load(file)  # plik z własnego prototypu

        imported = 0
        for name, embeddings in records.items():
            person = self.repository.get_person_by_name(name) or self.repository.add_person(Person(id=None, name=name))
            for embedding in embeddings:
                sample = self.repository.add_sample(FaceSample(id=None, person_id=person.id, source="legacy"))
                self.repository.save_embeddings(sample.id, "Facenet", [(ORIGINAL, np.asarray(embedding, dtype=np.float32))])
                imported += 1

        self._invalidate()
        logger.info("Zaimportowano %d próbek twarzy z %s", imported, path)
        return imported
