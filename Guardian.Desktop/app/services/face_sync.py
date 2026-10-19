"""Synchronizacja bazy twarzy z API: migawka → lokalny cache, wysyłka nowych zdjęć, przetwarzanie oczekujących.

Rozpoznawanie zawsze działa na lokalnym cache (szybko i offline); API jest źródłem prawdy.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ai.augmentation import ORIGINAL
from app.api.device import DeviceApi
from app.api.dto import FaceSync
from app.api.errors import ApiError, ApiUnavailable, DeviceRevoked
from app.models.person import FaceSample, PersonKind, SampleStatus
from app.repositories.face_repository import FaceRepository
from app.services.face_service import FaceEnrollmentError, FaceService
from app.utils.ids import new_id
from app.utils.image_utils import imread_unicode
from core.logger import get_logger

logger = get_logger(__name__)

RETRY_AFTER_ERROR = timedelta(hours=1)
MAX_DOWNLOADS_PER_ROUND = 5

Progress = Callable[[int, int], None]


class FaceSynchronizer:
    def __init__(self, faces: FaceService, repository: FaceRepository, clock: Callable[[], datetime] = datetime.now):
        self.faces = faces
        self.repository = repository
        self.clock = clock
        self._retry_after: dict[str, datetime] = {}   # zdjęcia z błędem 4xx — bez zapętlania żądań
        self.needs_embeddings: set[str] = set()      # zdjęcia, którym w API brakuje wektorów bieżącego modelu

    # --- migawka z API ---------------------------------------------------------------

    def apply_snapshot(self, snapshot: FaceSync, model: str) -> None:
        """Zastępuje lokalne osoby i zdjęcia z `remote_id` stanem z API.

        Elementy usunięte w API znikają lokalnie; zdjęcia jeszcze niewysłane (`synced = 0`) i odrzucone zostają.
        """
        remote_persons: set[str] = set()
        needs: set[str] = set()
        for identity in snapshot.identities:
            kind = PersonKind.USER if identity.kind == "User" else PersonKind.FAMILY
            person = self.faces.upsert_remote_person(identity.id, identity.display_name, kind, identity.user_id)
            remote_persons.add(identity.id)

            remote_samples: set[str] = set()
            for remote in identity.samples:
                remote_samples.add(remote.id)
                status = SampleStatus.PENDING if remote.status == "Pending" else SampleStatus.ACCEPTED
                local = self.repository.get_sample_by_remote_id(remote.id)
                if local is None:
                    local = self.repository.add_sample(FaceSample(
                        id=None, person_id=person.id, source="api", remote_id=remote.id, status=status, synced=True))
                elif (local.person_id, local.status, local.synced) != (person.id, status, True):
                    local.person_id, local.status, local.synced = person.id, status, True
                    self.repository.update_sample(local)
                if remote.embeddings:
                    self.repository.replace_embeddings(local.id, model, remote.embeddings.items())
                if status is SampleStatus.ACCEPTED and remote.needs_embeddings:
                    needs.add(remote.id)

            for local in self.repository.list_samples(person.id):
                if local.synced and local.remote_id not in remote_samples and local.status is not SampleStatus.REJECTED:
                    self.faces.remove_local_sample(local)

        for person in self.faces.list_persons():
            if person.remote_id is not None and person.remote_id not in remote_persons:
                logger.info("Profil %s usunięty w API — usuwam lokalnie", person.name)
                self.faces.delete_person(person.id)

        self.needs_embeddings = needs
        self.faces.invalidate_cache()

    # --- wysyłka nowych zdjęć ----------------------------------------------------------

    def upload_new_samples(self, api: DeviceApi, progress: Progress | None = None) -> int:
        """Zdjęcia dodane na tej stacji (z istniejącymi wektorami — bez ponownego liczenia)."""
        model = self.faces.model_name
        samples = self.repository.list_samples_to_upload()
        uploaded = 0
        for index, sample in enumerate(samples, start=1):
            if progress:
                progress(index, len(samples))
            if self._waiting(sample.remote_id):
                continue
            person = self.repository.get_person(sample.person_id)
            embeddings = self.repository.get_embeddings(sample.id, model)
            image_path = Path(sample.image_path)
            if person is None or not image_path.exists() or not any(v == ORIGINAL for v, _ in embeddings):
                continue  # brak pliku albo wektorów bieżącego modelu (policzy je ensure_embeddings)
            if sample.remote_id is None:  # zdjęcie sprzed podłączenia API
                sample.remote_id = new_id()
                self.repository.update_sample(sample)
            try:
                api.upload_face_sample(sample.remote_id, person.remote_id, model, embeddings, image_path)
            except (ApiUnavailable, DeviceRevoked):
                raise
            except ApiError as exc:
                self._defer(sample.remote_id, f"Wysyłka zdjęcia {sample.remote_id}", exc)
                continue
            sample.synced = True
            self.repository.update_sample(sample)
            uploaded += 1
        if uploaded:
            logger.info("Wysłano %d zdjęć twarzy do API", uploaded)
        return uploaded

    # --- przetwarzanie zdjęć z API ----------------------------------------------------

    def process_pending(self, api: DeviceApi) -> int:
        """Zdjęcia `Pending` (np. z telefonu): YOLO → wycięcie głowy → DeepFace → wynik do API."""
        if not self.faces.models_ready:
            return 0
        model = self.faces.model_name
        processed = 0
        for sample in self.repository.list_samples_by_status(SampleStatus.PENDING):
            if sample.remote_id is None or self._waiting(sample.remote_id):
                continue
            try:
                image = self._load_image(api, sample)
                try:
                    crop, embeddings = self.faces.extract_face(image)
                except FaceEnrollmentError as exc:
                    reason = str(exc)
                    self._ignore_processed(lambda: api.reject_face_sample(sample.remote_id, reason))
                    sample.status, sample.rejection_reason = SampleStatus.REJECTED, reason
                    self.repository.update_sample(sample)
                    logger.info("Odrzucono zdjęcie %s: %s", sample.remote_id, reason)
                    continue
                self._ignore_processed(lambda: api.accept_face_sample(sample.remote_id, model, embeddings))
            except (ApiUnavailable, DeviceRevoked):
                raise
            except ApiError as exc:
                self._defer(sample.remote_id, f"Przetwarzanie zdjęcia {sample.remote_id}", exc)
                continue

            old_image = sample.image_path
            sample.image_path = str(self.faces.save_face_image(sample.person_id, crop))
            sample.status = SampleStatus.ACCEPTED
            self.repository.update_sample(sample)
            self.repository.save_embeddings(sample.id, model, embeddings)
            if old_image:
                Path(old_image).unlink(missing_ok=True)
            processed += 1

        if processed:
            logger.info("Przetworzono %d oczekujących zdjęć twarzy", processed)
            self.faces.invalidate_cache()
        return processed

    def fill_missing_embeddings(self, api: DeviceApi) -> int:
        """Wektory bieżącego modelu dla przyjętych zdjęć, którym ich brakuje w API (np. po zmianie modelu)."""
        model = self.faces.model_name
        done = 0
        for remote_id in sorted(self.needs_embeddings):
            sample = self.repository.get_sample_by_remote_id(remote_id)
            if sample is None or self._waiting(remote_id):
                self.needs_embeddings.discard(remote_id)
                continue
            embeddings = self.repository.get_embeddings(sample.id, model)
            try:
                if not embeddings:
                    if not self.faces.models_ready:
                        continue
                    embeddings = self._compute_embeddings(self._load_image(api, sample))
                    if not embeddings:
                        continue
                    self.repository.save_embeddings(sample.id, model, embeddings)
                api.put_embeddings(remote_id, model, embeddings)
            except (ApiUnavailable, DeviceRevoked):
                raise
            except ApiError as exc:
                self._defer(remote_id, f"Embeddingi zdjęcia {remote_id}", exc)
                continue
            self.needs_embeddings.discard(remote_id)
            done += 1
        if done:
            self.faces.invalidate_cache()
        return done

    def download_missing_images(self, api: DeviceApi) -> int:
        """Pliki zdjęć dodanych na innych stacjach — do podglądu na ekranie „Znane twarze”."""
        downloaded = 0
        for sample in self.repository.list_samples_by_status(SampleStatus.ACCEPTED):
            if downloaded >= MAX_DOWNLOADS_PER_ROUND:
                break
            if sample.image_path or not sample.remote_id or not sample.synced or self._waiting(sample.remote_id):
                continue
            try:
                self._load_image(api, sample)
            except (ApiUnavailable, DeviceRevoked):
                raise
            except ApiError as exc:
                self._defer(sample.remote_id, f"Pobieranie zdjęcia {sample.remote_id}", exc)
                continue
            downloaded += 1
        return downloaded

    # --- pomocnicze ------------------------------------------------------------------

    def _compute_embeddings(self, image: np.ndarray) -> list[tuple[str, np.ndarray]]:
        """Zdjęcie z telefonu → wycięcie twarzy; zdjęcie, które już jest wycinkiem twarzy → bezpośrednio."""
        try:
            return self.faces.extract_face(image)[1]
        except FaceEnrollmentError:
            embeddings = self.faces.embed_variants(image)
            return embeddings if any(v == ORIGINAL for v, _ in embeddings) else []

    def _load_image(self, api: DeviceApi, sample: FaceSample) -> np.ndarray:
        """Obraz z dysku albo pobrany z API (i zapisany lokalnie)."""
        if sample.image_path:
            image = imread_unicode(sample.image_path)
            if image is not None:
                return image
        data = api.download_face_sample(sample.remote_id)
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ApiError(415, "unsupported_media_type", "Nie można odczytać pliku zdjęcia z API.")
        sample.image_path = str(self.faces.save_face_image(sample.person_id, image))
        self.repository.update_sample(sample)
        return image

    @staticmethod
    def _ignore_processed(call: Callable[[], None]) -> None:
        """409 `sample_already_processed`: inna stacja zdążyła pierwsza — traktujemy jak sukces."""
        try:
            call()
        except ApiError as exc:
            if exc.code != "sample_already_processed":
                raise

    def _waiting(self, remote_id: str | None) -> bool:
        until = self._retry_after.get(remote_id) if remote_id else None
        return until is not None and self.clock() < until

    def _defer(self, remote_id: str, what: str, error: ApiError) -> None:
        logger.warning("%s nie powiodło się (%s) — ponowienie za godzinę", what, error)
        self._retry_after[remote_id] = self.clock() + RETRY_AFTER_ERROR
