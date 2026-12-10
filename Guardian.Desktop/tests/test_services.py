import sqlite3
from pathlib import Path
from datetime import datetime

import numpy as np
import pytest

from ai.augmentation import AUGMENTATIONS, generate_variants
from ai.yolo_detector import YoloDetector, is_night_frame, resolve_class_ids
from app.config.sensitivity import get_profile
from app.config.settings import DEFAULT_YOLO_MODEL, FACE_THRESHOLD
from app.models.app_settings import AiSettings, YoloModelOption
from app.models.camera import Camera
from app.models.incident import IncidentReason, IncidentStatus, UploadState
from app.models.person import SampleStatus
from app.repositories.camera_repository import JsonCameraRepository
from app.repositories.database import SCHEMA_VERSION, Database
from app.repositories.face_repository import SqliteFaceRepository
from app.repositories.incident_repository import SqliteIncidentRepository
from app.repositories.settings_repository import JsonSettingsRepository
from app.services.camera_service import CameraService
from app.services.clip_recorder import ClipRecorder
from app.services.event_tracker import EventSummary
from app.services.face_service import FaceService
from app.services.incident_service import IncidentService
from app.services.settings_service import SettingsService, base_model_id, discover_yolo_models, legacy_model_id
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


def test_face_service_stores_variants(database, tmp_path):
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

    # zdjęcie bez embeddingów (np. po migracji do v5) jest przeliczane ze zapisanego pliku
    sample_id = service.list_samples(person.id)[0].id
    service.repository.replace_embeddings(sample_id, [])
    service.invalidate_cache()
    assert service.known_faces() == {}
    assert service.ensure_embeddings() == (1, 0)
    assert len(service.repository.get_embeddings(sample_id)) == len(AUGMENTATIONS) + 1

    service.delete_person(person.id)
    assert service.known_faces() == {}


V4_FACE_TABLES = """
CREATE TABLE persons (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, remote_id TEXT UNIQUE,
    kind TEXT NOT NULL DEFAULT 'family', remote_user_id TEXT, created_at TEXT NOT NULL);
CREATE TABLE face_samples (id INTEGER PRIMARY KEY AUTOINCREMENT, person_id INTEGER NOT NULL, image_path TEXT,
    source TEXT NOT NULL, created_at TEXT NOT NULL, remote_id TEXT, status TEXT NOT NULL DEFAULT 'accepted',
    rejection_reason TEXT, synced INTEGER NOT NULL DEFAULT 0);
CREATE TABLE face_embeddings (id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id INTEGER NOT NULL, model TEXT NOT NULL,
    variant TEXT NOT NULL, embedding BLOB NOT NULL, UNIQUE (sample_id, model, variant));
CREATE INDEX idx_face_embeddings_model ON face_embeddings(model, variant);
"""


def test_new_database_has_current_schema(tmp_path):
    database = Database(tmp_path / "new.db")
    assert database.query_one("PRAGMA user_version")[0] == SCHEMA_VERSION
    columns = {row[1] for row in database.query("PRAGMA table_info(face_embeddings)")}
    assert columns == {"id", "sample_id", "variant", "embedding"}
    tables = {row[0] for row in database.query("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"persons", "face_samples", "face_embeddings", "incidents", "outbox"} <= tables
    database.close()


def test_database_migrates_v4_to_v5_keeping_only_sface(tmp_path):
    """v5: kolumna `model` znika, embeddingi Facenet/Facenet512 są usuwane, osoby i zdjęcia zostają."""
    path = tmp_path / "v4.db"
    conn = sqlite3.connect(path)
    conn.executescript(V4_FACE_TABLES)
    conn.execute("INSERT INTO persons (id, name, created_at) VALUES (1, 'Dawid', '2026-10-19T12:00:00')")
    conn.execute("INSERT INTO face_samples (id, person_id, image_path, source, created_at) VALUES (5, 1, 'a.jpg', 'camera', '2026-10-19')")
    for model, dim in (("Facenet512", 512), ("Facenet", 128), ("SFace", 128)):
        conn.execute("INSERT INTO face_embeddings (sample_id, model, variant, embedding) VALUES (5, ?, 'original', ?)",
                     (model, np.ones(dim, np.float32).tobytes()))
    conn.execute("PRAGMA user_version = 4")
    conn.commit()
    conn.close()

    database = Database(path)
    assert database.query_one("PRAGMA user_version")[0] == 5
    faces = SqliteFaceRepository(database)
    assert faces.list_persons()[0].sample_count == 1
    assert [(v, e.shape) for v, e in faces.get_embeddings(5)] == [("original", (128,))]   # tylko SFace
    assert (tmp_path / "v4.db.v4.bak").exists()
    database.close()


def test_database_older_than_v4_is_refused(tmp_path):
    path = tmp_path / "v3.db"
    conn = sqlite3.connect(path)
    conn.executescript("CREATE TABLE persons (id INTEGER PRIMARY KEY); PRAGMA user_version = 3;")
    conn.close()
    with pytest.raises(RuntimeError, match="v3"):
        Database(path)


def test_settings_service_profiles_and_persistence(tmp_path):
    options = [YoloModelOption("yolo26m-night_V1", "yolo26m", "night.pt"), YoloModelOption("yolov8m", "yolov8m", "v8m.pt")]
    service = SettingsService(JsonSettingsRepository(tmp_path / "s.json"), options)
    assert service.current.sensitivity == 3
    assert service.current.yolo_model == "yolo26m-night_V1"   # domyślny yolo26m -> jego wersja po fine-tuningu
    assert service.face_threshold() == FACE_THRESHOLD

    service.save(AiSettings(sensitivity=1, yolo_model="yolov8m", augmentation=False))
    reloaded = SettingsService(JsonSettingsRepository(tmp_path / "s.json"), options)
    assert not reloaded.current.augmentation and reloaded.yolo_model_path() == "v8m.pt"
    assert reloaded.face_threshold() == round(FACE_THRESHOLD * 1.2, 4)
    assert reloaded.night_yolo_model_path() is None          # jeden model na całą dobę

    service.save(AiSettings(sensitivity=3, yolo_model="yolov8m", night_yolo_model="yolo26m-night_V1"))
    again = SettingsService(JsonSettingsRepository(tmp_path / "s.json"), options)
    assert again.night_yolo_model_path() is None and again.current.night_yolo_model == ""   # stary model nocny ignorowany

    (tmp_path / "s.json").write_text('{"sensitivity": 9, "face_model": "Nieznany", "yolo_model": "brak", "night_yolo_model": "brak"}')
    broken = SettingsService(JsonSettingsRepository(tmp_path / "s.json"), options)
    assert broken.current == AiSettings(sensitivity=5, yolo_model="yolo26m-night_V1", augmentation=True)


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


def test_is_night_frame_detects_ir_and_dark_frames():
    rng = np.random.default_rng(0)
    day = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    gray = np.repeat(rng.integers(60, 200, (120, 160, 1), dtype=np.uint8), 3, axis=2)   # kamera IR
    dark = (day * 0.15).astype(np.uint8)
    assert not is_night_frame(day)
    assert is_night_frame(gray) and is_night_frame(dark)


class _FakeYolo:
    def __init__(self, tag):
        self.tag, self.calls = tag, 0

    def __call__(self, frame, **kwargs):
        self.calls += 1

        class _Result:
            boxes = []
        return [_Result()]


def test_detector_uses_night_model_only_for_night_frames():
    detector = YoloDetector("day.pt")
    detector.model, detector.night_model = _FakeYolo("day"), _FakeYolo("night")
    color = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    ir = np.full((64, 64, 3), 120, dtype=np.uint8)
    detector.detect(color)
    assert detector.last_mode == "day" and detector.model.calls == 1
    detector.detect(ir)
    assert detector.last_mode == "night" and detector.night_model.calls == 1
    detector.set_night_model(None)
    detector.detect(ir)
    assert detector.last_mode == "day" and detector.model.calls == 2


def test_app_offers_one_model_per_benchmark_model():
    from app.config.settings import YOLO_MODELS
    options = discover_yolo_models()
    assert [base_model_id(o.id) for o in options] == [m for m in YOLO_MODELS if m in {base_model_id(o.id) for o in options}]
    assert len({base_model_id(o.id) for o in options}) == len(options)   # bez osobnych modeli nocnych
    assert all(Path(o.path).exists() for o in options)


def test_fine_tuned_model_replaces_base_model(tmp_path, monkeypatch):
    from app.config import settings as config
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "yolo26m.pt").write_bytes(b"")
    (tmp_path / "models" / "yolov8n.pt").write_bytes(b"")
    for run in ("yolo26m-night_V1_S10842_E40_IMG800_B16", "yolo26m-night_V2_S24000_E40_IMG800_B16"):
        (tmp_path / "trained" / run / "weights").mkdir(parents=True)
        (tmp_path / "trained" / run / "weights" / "best.pt").write_bytes(b"")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "TRAINED_YOLO_DIR", tmp_path / "trained")
    ids = [o.id for o in discover_yolo_models()]
    assert ids == ["yolo26m-night_V2_S24000_E40_IMG800_B16", "yolov8n"]   # najnowsza wersja nocna zamiast bazowej


def test_old_yolo_model_ids_are_mapped(tmp_path):
    assert legacy_model_id("best.pt") == "yolo26s"
    assert legacy_model_id("yolo26m.pt") == "yolo26m"
    assert legacy_model_id("yolov8m_V1_S10000_E150_IMG800") == "yolov8m"
    assert legacy_model_id("yolo26m-night_V1_S10842_E40_IMG800_B16") == "yolo26m-night_V1_S10842_E40_IMG800_B16"
    options = [YoloModelOption("yolo26m", "", "a.pt"), YoloModelOption("yolo26s", "", "b.pt"),
               YoloModelOption("yolo26m-night_V1", "", "n.pt", night_only=True)]
    (tmp_path / "s.json").write_text('{"yolo_model": "best.pt", "night_yolo_model": "yolo26m-night_V1"}')
    service = SettingsService(JsonSettingsRepository(tmp_path / "s.json"), options)
    assert (service.current.yolo_model, service.night_yolo_model_path()) == ("yolo26s", None)
    (tmp_path / "s.json").write_text('{"yolo_model": "yolo26m-night_V1"}')   # model po fine-tuningu działa całą dobę
    assert SettingsService(JsonSettingsRepository(tmp_path / "s.json"), options).current.yolo_model == "yolo26m-night_V1"
    (tmp_path / "s.json").write_text('{"yolo_model": "yolo26m_V1_S10000_E150_IMG800"}')   # stary model bazowy -> wersja nocna
    only_tuned = [YoloModelOption("yolo26m-night_V1", "", "n.pt"), YoloModelOption("yolo26s", "", "b.pt")]
    assert SettingsService(JsonSettingsRepository(tmp_path / "s.json"), only_tuned).current.yolo_model == "yolo26m-night_V1"
