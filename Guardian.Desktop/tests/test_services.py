import sqlite3
from datetime import datetime

import numpy as np
import pytest

from ai.augmentation import AUGMENTATIONS, generate_variants
from ai.types import Detection
from ai.yolo_detector import resolve_class_ids
from app.config.sensitivity import get_profile
from app.config.settings import DEFAULT_FACE_MODEL, FACE_MODELS
from app.models.app_settings import AiSettings, YoloModelOption
from app.models.camera import Camera
from app.models.incident import IncidentReason, IncidentStatus
from app.models.user import UserRole
from app.repositories.camera_repository import JsonCameraRepository
from app.repositories.database import Database
from app.repositories.face_repository import SqliteFaceRepository
from app.repositories.incident_repository import SqliteIncidentRepository
from app.repositories.settings_repository import JsonSettingsRepository
from app.repositories.user_repository import SqliteUserRepository
from app.services.auth_service import AuthError, AuthService, hash_password, verify_password
from app.services.camera_service import CameraService
from app.services.clip_recorder import ClipRecorder
from app.services.event_tracker import EventSummary
from app.services.face_service import FaceService
from app.services.incident_service import IncidentService
from app.services.settings_service import SettingsService
from app.services.user_service import UserService


def test_password_hashing():
    stored = hash_password("tajne123")
    assert verify_password("tajne123", stored)
    assert not verify_password("inne", stored)


def test_first_account_is_admin_and_login_works(database):
    auth = AuthService(SqliteUserRepository(database))
    assert not auth.has_users()
    owner = auth.register_owner("dawid", "d@example.com", "Dawid", "M", "haslo123")
    assert owner.role is UserRole.ADMIN

    with pytest.raises(AuthError):
        auth.register_owner("drugi", "x@example.com", "A", "B", "haslo123")
    with pytest.raises(AuthError):
        auth.login("dawid", "zle-haslo")
    assert auth.login("DAWID", "haslo123").id == owner.id


def test_user_management_rules(database):
    repo = SqliteUserRepository(database)
    auth = AuthService(repo)
    users = UserService(repo, auth)
    owner = auth.register_owner("dawid", "d@example.com", "Dawid", "M", "haslo123")

    member = users.add_member("anna", "a@example.com", "Anna", "K", "haslo123")
    assert member.role is UserRole.MEMBER
    with pytest.raises(AuthError):
        users.add_member("anna", "a2@example.com", "Anna", "K", "haslo123")
    with pytest.raises(AuthError):
        users.delete_user(owner.id)  # nie można usunąć siebie
    with pytest.raises(AuthError):
        users.set_role(owner.id, UserRole.MEMBER)  # ostatni administrator

    users.set_active(member.id, False)
    with pytest.raises(AuthError):
        auth.login("anna", "haslo123")

    auth.login("dawid", "haslo123")
    auth.current_user = member  # członek rodziny nie ma uprawnień
    with pytest.raises(AuthError):
        users.add_member("piotr", "p@example.com", "Piotr", "W", "haslo123")


def test_camera_ids_do_not_collide_after_removal(tmp_path):
    service = CameraService(JsonCameraRepository(tmp_path / "cams.json"))  # domyślnie cam-1
    second = service.add_camera("Garaż", "1")
    service.remove_camera("cam-1")
    third = service.add_camera("Ogród", "2")
    assert second.id == "cam-2" and third.id == "cam-3"
    with pytest.raises(ValueError):
        service.add_camera("Duplikat", "2")
    assert [c.id for c in CameraService(JsonCameraRepository(tmp_path / "cams.json")).list_cameras()] == ["cam-2", "cam-3"]


def test_incident_lifecycle(database, tmp_path):
    service = IncidentService(SqliteIncidentRepository(database), tmp_path / "thumbs")
    summary = EventSummary(
        camera_id="cam-1",
        started_at=datetime(2026, 10, 19, 12, 0, 0),
        ended_at=datetime(2026, 10, 19, 12, 0, 9),
        reason=IncidentReason.UNKNOWN_FACE,
        persons_count=1,
        recognized_names=[],
        suspicious_frames=5,
        unknown_frames=5,
        snapshot=np.zeros((720, 1280, 3), np.uint8),
    )
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")

    incident = service.create_from_event(Camera("cam-1", "Wejście", "0"), summary, video)
    assert incident.id is not None and incident.duration_seconds == 9
    assert incident.thumbnail_path and (tmp_path / "thumbs" / "clip.jpg").exists()
    assert service.count(IncidentStatus.NEW) == 1

    service.set_status(incident.id, IncidentStatus.FALSE_ALARM)
    assert service.count(IncidentStatus.NEW) == 0
    service.delete_incident(incident.id)
    assert service.count() == 0 and not video.exists()


class FakeDetector:
    is_loaded = True

    def detect(self, frame):
        return [], [Detection((10, 10, 110, 110), 0.9)]


class FakeEmbedder:
    """Embedding = średnia jasność kanałów — warianty (rozmycie, przyciemnienie) dają różne wektory."""

    is_loaded = True

    def __init__(self, model_name="Facenet"):
        self.model_name = model_name

    def embed(self, image):
        return image.reshape(-1, 3).mean(axis=0).astype(np.float32) + 1


def test_face_service_stores_variants_per_model(database, tmp_path):
    embedder = FakeEmbedder()
    service = FaceService(SqliteFaceRepository(database), FakeDetector(), embedder, tmp_path)
    person = service.create_person("Anna")
    assert service.known_faces() == {}

    frame = np.random.default_rng(1).integers(0, 255, (200, 200, 3), dtype=np.uint8)
    service.add_sample_from_frame(person.id, frame)
    assert service.known_faces()["Anna"].shape == (len(AUGMENTATIONS) + 1, 3)
    assert service.list_persons()[0].sample_count == 1

    service.use_augmentation = False  # tylko oryginał
    assert service.known_faces()["Anna"].shape == (1, 3)

    embedder.model_name = "ArcFace"  # inny model: baza pusta, dopóki nie przeliczymy
    service.invalidate_cache()
    assert service.known_faces() == {}
    assert service.ensure_embeddings() == (1, 0)
    assert service.known_faces()["Anna"].shape == (1, 3)

    service.delete_person(person.id)
    assert service.known_faces() == {}


def test_database_migrates_v1_face_samples(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE persons (id INTEGER PRIMARY KEY, name TEXT, user_id INTEGER, created_at TEXT);"
        "CREATE TABLE face_samples (id INTEGER PRIMARY KEY, person_id INTEGER, embedding BLOB NOT NULL,"
        " image_path TEXT, source TEXT, created_at TEXT);"
    )
    conn.execute("INSERT INTO persons VALUES (1, 'Dawid', NULL, '2026-10-19T12:00:00')")
    conn.execute("INSERT INTO face_samples VALUES (7, 1, ?, 'x.jpg', 'camera', '2026-10-19T12:00:00')",
                 (np.ones(128, np.float32).tobytes(),))
    conn.commit()
    conn.close()

    database = Database(path)
    repo = SqliteFaceRepository(database)
    assert [s.id for s in repo.list_samples(1)] == [7]
    assert repo.embeddings_by_person("Facenet")["Dawid"].shape == (1, 128)
    assert repo.embeddings_by_person("ArcFace") == {}
    database.close()


def test_settings_service_profiles_and_persistence(tmp_path):
    options = [YoloModelOption("best.pt", "best.pt", "best.pt"), YoloModelOption("yolov8m", "yolov8m", "v8m.pt")]
    service = SettingsService(JsonSettingsRepository(tmp_path / "s.json"), options)
    assert service.current.sensitivity == 3
    assert service.face_threshold() == FACE_MODELS[DEFAULT_FACE_MODEL][0]

    service.save(AiSettings(sensitivity=1, face_model="Facenet", yolo_model="yolov8m", augmentation=False))
    reloaded = SettingsService(JsonSettingsRepository(tmp_path / "s.json"), options)
    assert reloaded.current.face_model == "Facenet" and reloaded.yolo_model_path() == "v8m.pt"
    assert reloaded.face_threshold() == round(0.40 * 1.2, 4)

    (tmp_path / "s.json").write_text('{"sensitivity": 9, "face_model": "Nieznany", "yolo_model": "brak"}')
    broken = SettingsService(JsonSettingsRepository(tmp_path / "s.json"), options)
    assert broken.current == AiSettings(sensitivity=5, face_model=DEFAULT_FACE_MODEL, yolo_model="best.pt", augmentation=True)


def test_sensitivity_levels_are_monotonic():
    levels = [get_profile(level) for level in range(1, 6)]
    factors = [p.threshold_factor for p in levels]
    frames = [p.min_suspicious_frames for p in levels]
    assert factors == sorted(factors, reverse=True)
    assert frames == sorted(frames, reverse=True)
    assert levels[-1].known_override_ratio is None


def test_yolo_class_ids_from_names():
    assert resolve_class_ids({0: "Person", 1: "Human head"}) == (0, 1)
    assert resolve_class_ids({0: "head", 1: "person"}) == (1, 0)
    with pytest.raises(ValueError):
        resolve_class_ids({0: "person", 1: "bicycle", 2: "car"})


def test_augmentation_variants_keep_shape():
    face = np.random.default_rng(2).integers(0, 255, (120, 100, 3), dtype=np.uint8)
    variants = generate_variants(face)
    assert variants[0][0] == "original"
    assert all(image.shape == face.shape and image.dtype == np.uint8 for _, image in variants)
    assert len(generate_variants(face, augment=False)) == 1


def test_clip_recorder_pre_buffer_and_discard(tmp_path):
    recorder = ClipRecorder(tmp_path, pre_event_seconds=1.0, fallback_fps=10)
    frame = np.zeros((120, 160, 3), np.uint8)
    for i in range(20):  # 2 s klatek, w buforze zostaje ~1 s
        recorder.push(frame, i * 0.1)

    recorder.start("event")
    for i in range(20, 30):
        recorder.push(frame, i * 0.1)
    kept = recorder.stop(keep=True)
    assert kept is not None and kept.exists() and kept.stat().st_size > 0

    recorder.start("discarded")
    recorder.push(frame, 5.0)
    assert recorder.stop(keep=False) is None
    assert not (tmp_path / "discarded.mp4").exists()
