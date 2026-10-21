import sqlite3
from datetime import datetime

import numpy as np
import pytest

from ai.augmentation import AUGMENTATIONS, generate_variants
from ai.yolo_detector import resolve_class_ids
from app.config.sensitivity import get_profile
from app.config.settings import DEFAULT_FACE_MODEL, FACE_MODELS
from app.models.app_settings import AiSettings, YoloModelOption
from app.models.camera import Camera
from app.models.incident import IncidentReason, IncidentStatus, UploadState
from app.models.person import SampleStatus
from app.repositories.camera_repository import JsonCameraRepository
from app.repositories.database import SCHEMA_V2, Database
from app.repositories.face_repository import SqliteFaceRepository
from app.repositories.incident_repository import SqliteIncidentRepository
from app.repositories.settings_repository import JsonSettingsRepository
from app.services.camera_service import CameraService
from app.services.clip_recorder import ClipRecorder
from app.services.event_tracker import EventSummary
from app.services.face_service import FaceService
from app.services.incident_service import IncidentService
from app.services.settings_service import SettingsService
from fakes import FakeDetector, FakeEmbedder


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


def test_database_migrates_v2_to_v3_keeping_data(tmp_path):
    """v3: konta lokalne znikają (są w API), osoby/zdjęcia/incydenty zostają, historia czeka jako „local”."""
    path = tmp_path / "v2.db"
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA_V2)
    conn.execute("INSERT INTO users (login, email, first_name, last_name, password_hash, role, created_at)"
                 " VALUES ('dawid', 'd@example.com', 'D', 'M', 'x', 'admin', '2026-10-19T12:00:00')")
    conn.execute("INSERT INTO persons (id, name, user_id, created_at) VALUES (1, 'Dawid', 1, '2026-10-19T12:00:00')")
    conn.execute("INSERT INTO face_samples (id, person_id, image_path, source, created_at) VALUES (5, 1, 'a.jpg', 'camera', '2026-10-19T12:00:00')")
    conn.execute("INSERT INTO face_embeddings (sample_id, model, variant, embedding) VALUES (5, 'Facenet512', 'original', ?)",
                 (np.ones(512, np.float32).tobytes(),))
    conn.execute("INSERT INTO incidents (camera_id, camera_name, reason, status, started_at, ended_at)"
                 " VALUES ('cam-1', 'Wejście', 'no_face', 'new', '2026-10-19T12:00:00', '2026-10-19T12:00:05')")
    conn.execute("PRAGMA user_version = 2")
    conn.commit()
    conn.close()

    database = Database(path)
    tables = {row[0] for row in database.query("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert "users" not in tables and "outbox" in tables
    faces = SqliteFaceRepository(database)
    person = faces.list_persons()[0]
    assert (person.name, person.remote_id, person.sample_count) == ("Dawid", None, 1)
    sample = faces.list_samples(1)[0]
    assert sample.status is SampleStatus.ACCEPTED and not sample.synced
    incident = SqliteIncidentRepository(database).list()[0]
    assert incident.upload_state is UploadState.LOCAL and incident.remote_id is None and incident.note is None
    assert database.query_one("PRAGMA foreign_key_check") is None
    assert database.query_one("PRAGMA user_version")[0] == 4  # v4: notatki do zdarzeń
    assert (tmp_path / "v2.db.v2.bak").exists()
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


def test_incident_note_saved_and_queued_with_status(database, tmp_path):
    """Notatka jak w aplikacji mobilnej: zapis lokalny + wysyłka do API razem ze statusem (także bez zmiany statusu)."""
    from app.repositories.outbox_repository import SqliteOutboxRepository
    from app.services.incident_service import NOTE_MAX_LENGTH, OUTBOX_INCIDENT_STATUS

    outbox = SqliteOutboxRepository(database)
    repository = SqliteIncidentRepository(database)
    service = IncidentService(repository, tmp_path / "thumbs", outbox=outbox)
    summary = EventSummary(camera_id="cam-1", started_at=datetime(2026, 10, 19, 12, 0, 0), ended_at=datetime(2026, 10, 19, 12, 0, 5),
                           reason=IncidentReason.NO_FACE, persons_count=1, recognized_names=[], suspicious_frames=1,
                           unknown_frames=0, snapshot=None)
    incident = service.create_from_event(Camera("cam-1", "Wejście", "0"), summary, None)
    incident.upload_state = UploadState.DONE  # już na serwerze — zmiany idą przez kolejkę
    repository.update_upload(incident)

    service.set_status(incident.id, IncidentStatus.FALSE_ALARM, "  kurier  ")
    assert service.get(incident.id).note == "kurier"
    service.save_note(incident.id, "x" * (NOTE_MAX_LENGTH + 50))
    assert len(service.get(incident.id).note) == NOTE_MAX_LENGTH
    service.save_note(incident.id, "   ")
    assert service.get(incident.id).note is None
    service.set_status(incident.id, IncidentStatus.CONFIRMED)  # bez notatki — notatka bez zmian (brak)

    payloads = [entry.payload for entry in outbox.due(datetime(2100, 1, 1), 10)]
    assert all(entry["incidentId"] == incident.remote_id for entry in payloads)
    assert [(p["status"], p["note"]) for p in payloads] == [
        ("FalseAlarm", "kurier"), ("FalseAlarm", "x" * NOTE_MAX_LENGTH), ("FalseAlarm", ""), ("Confirmed", ""),
    ]
