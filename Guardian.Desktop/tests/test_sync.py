"""Synchronizacja w tle: wieloetapowa wysyłka incydentów, tryb offline, outbox i scalanie bazy twarzy."""

import json
from datetime import datetime, timedelta

import cv2
import httpx
import numpy as np
import pytest
import respx

from app.api.connection import ApiConnection, ApiOptions
from app.api.credentials import CredentialStore, DeviceCredentials
from app.api.dto import FaceSync, FaceSyncIdentity, FaceSyncSample
from app.models.incident import Incident, IncidentReason, IncidentStatus, UploadState
from app.models.person import FaceSample, PersonKind, SampleStatus
from app.repositories.face_repository import SqliteFaceRepository
from app.repositories.incident_repository import SqliteIncidentRepository
from app.repositories.outbox_repository import SqliteOutboxRepository
from app.services.face_service import OUTBOX_SAMPLE_DELETE, FaceService
from app.services.face_sync import FaceSynchronizer
from app.services.incident_service import OUTBOX_INCIDENT_STATUS
from app.services.sync_service import SyncService, SyncState
from app.utils.ids import new_id
from fakes import FakeDetector, FakeEmbedder

BASE = "http://api.test"
MODEL = "Facenet512"
API = "/api/v1/devices/me"


class Clock:
    def __init__(self):
        self.now = datetime(2026, 10, 20, 12, 0, 0)

    def __call__(self):
        return self.now


class Env:
    """Lokalna baza + sparowana stacja + SyncService ze sterowanym zegarem."""

    def __init__(self, database, tmp_path, session=None, heads=True):
        self.clock = Clock()
        store = CredentialStore(tmp_path / "device.json", use_keyring=False)
        store.save(DeviceCredentials(BASE, "dev-1", "Salon", "fam-1", "Dom", "gdk_test"))
        self.connection = ApiConnection(store, ApiOptions(default_base_url=BASE))
        self.faces_repo = SqliteFaceRepository(database)
        self.incidents = SqliteIncidentRepository(database)
        self.outbox = SqliteOutboxRepository(database, clock=self.clock)
        self.faces = FaceService(self.faces_repo, FakeDetector(heads), FakeEmbedder(MODEL), tmp_path / "faces", outbox=self.outbox)
        self.face_sync = FaceSynchronizer(self.faces, self.faces_repo, clock=self.clock)
        self.sync = SyncService(self.connection, self.faces, self.face_sync, self.faces_repo, self.incidents, self.outbox,
                                app_version="test", session_provider=lambda: session, clock=self.clock)
        self.tmp_path = tmp_path

    def add_incident(self, video=True, status=IncidentStatus.NEW) -> Incident:
        video_path = self.tmp_path / "clip.mp4"
        video_path.write_bytes(b"\x00" * 1024)
        thumb_path = self.tmp_path / "clip.jpg"
        thumb_path.write_bytes(b"\xff\xd8\xff\xd9")
        return self.incidents.add(Incident(
            id=None, camera_id="cam-1", camera_name="Wejście", reason=IncidentReason.UNKNOWN_FACE,
            started_at=datetime(2026, 10, 20, 11, 59, 0), ended_at=datetime(2026, 10, 20, 11, 59, 9),
            video_path=str(video_path) if video else None, thumbnail_path=str(thumb_path), persons_count=1,
            remote_id=new_id(), upload_state=UploadState.NEW, status=status,
        ))


def problem(status: int, code: str) -> httpx.Response:
    return httpx.Response(status, json={"status": status, "title": "błąd", "code": code})


@pytest.fixture
def api():
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        mock.put(f"{API}/heartbeat").respond(204)
        mock.get(f"{API}/face-sync").respond(304)
        yield mock


def test_incident_uploaded_in_steps(database, tmp_path, api):
    env = Env(database, tmp_path)
    incident = env.add_incident()
    create = api.post(f"{API}/incidents").respond(201, json={})
    video = api.put(f"{API}/incidents/{incident.remote_id}/video").respond(204)
    thumbnail = api.put(f"{API}/incidents/{incident.remote_id}/thumbnail").respond(204)

    env.sync.run_once()

    payload = json.loads(create.calls.last.request.content)
    assert payload["id"] == incident.remote_id and payload["reason"] == "UnknownFace"
    assert payload["cameraLocalId"] == "cam-1" and payload["startedAt"].endswith("Z")
    assert video.calls.last.request.headers["Content-Type"] == "video/mp4"
    assert video.calls.last.request.content == b"\x00" * 1024
    assert thumbnail.called
    assert env.incidents.get(incident.id).upload_state is UploadState.DONE
    assert env.sync.status.state is SyncState.ONLINE


def test_offline_incident_sent_after_reconnect_without_duplicates(database, tmp_path, api):
    env = Env(database, tmp_path)
    incident = env.add_incident(video=False)
    api.put(f"{API}/heartbeat").mock(side_effect=httpx.ConnectError("refused"))
    create = api.post(f"{API}/incidents").respond(201, json={})
    api.put(f"{API}/incidents/{incident.remote_id}/thumbnail").respond(204)

    env.sync.run_once()
    assert env.sync.status.state is SyncState.OFFLINE
    assert env.incidents.get(incident.id).upload_state is UploadState.NEW

    env.sync.run_once()  # backoff — w tej samej chwili brak kolejnej próby
    assert api.routes[0].call_count == 1

    api.put(f"{API}/heartbeat").respond(204)
    env.clock.now += timedelta(seconds=3)
    env.sync.run_once()
    env.sync.run_once()

    assert env.incidents.get(incident.id).upload_state is UploadState.DONE
    assert create.call_count == 1


def test_client_error_defers_incident_instead_of_looping(database, tmp_path, api):
    env = Env(database, tmp_path)
    incident = env.add_incident()
    create = api.post(f"{API}/incidents").mock(return_value=problem(400, "validation_failed"))

    env.sync.run_once()
    env.sync.run_once()

    stored = env.incidents.get(incident.id)
    assert create.call_count == 1
    assert stored.upload_state is UploadState.NEW and stored.sync_attempts == 1
    assert stored.next_sync_at == env.clock.now + timedelta(hours=1) and stored.last_sync_error


def test_status_changed_before_upload_is_queued_after_metadata(database, tmp_path, api):
    env = Env(database, tmp_path)
    incident = env.add_incident(video=False, status=IncidentStatus.FALSE_ALARM)
    api.post(f"{API}/incidents").respond(201, json={})
    api.put(f"{API}/incidents/{incident.remote_id}/thumbnail").respond(204)

    env.sync.run_once()

    entry = env.outbox.due(env.clock.now + timedelta(days=1), 10)[0]
    assert entry.kind == OUTBOX_INCIDENT_STATUS and entry.payload["status"] == "FalseAlarm"
    assert entry.last_error == "Czeka na zalogowanie użytkownika"  # brak sesji — wpis czeka, nie jest porzucany


def test_outbox_sample_delete_and_cameras(database, tmp_path, api):
    env = Env(database, tmp_path)
    env.outbox.enqueue(OUTBOX_SAMPLE_DELETE, {"sampleId": "s-gone"})
    env.outbox.enqueue("cameras", {"cameras": [{"localId": "cam-1", "name": "Wejście"}]}, replace_pending=True)
    env.outbox.enqueue("cameras", {"cameras": [{"localId": "cam-2", "name": "Garaż"}]}, replace_pending=True)
    api.delete(f"{API}/face-samples/s-gone").mock(return_value=problem(404, "not_found"))
    cameras = api.put(f"{API}/cameras").respond(200, json=[])

    env.sync.run_once()

    assert env.outbox.count() == 0  # 404 przy usuwaniu = już usunięte
    assert cameras.call_count == 1  # tylko najnowsza lista kamer
    assert json.loads(cameras.calls.last.request.content)["cameras"][0]["localId"] == "cam-2"


def test_revoked_device_stops_sync(database, tmp_path, api):
    env = Env(database, tmp_path)
    api.put(f"{API}/heartbeat").mock(return_value=problem(401, "invalid_device_key"))

    env.sync.run_once()
    env.sync.run_once()

    assert env.sync.status.state is SyncState.REVOKED
    assert api.routes[0].call_count == 1


def _sample_with_embeddings(env: Env, person_id: int, *, synced: bool, remote_id: str | None = None) -> FaceSample:
    path = env.tmp_path / f"{new_id()}.jpg"
    cv2.imwrite(str(path), np.full((120, 120, 3), 128, np.uint8))
    sample = env.faces_repo.add_sample(FaceSample(None, person_id, image_path=str(path), remote_id=remote_id or new_id(), synced=synced))
    env.faces_repo.save_embeddings(sample.id, MODEL, [("original", np.ones(3, np.float32))])
    return sample


def test_snapshot_replaces_cache_but_keeps_unsent_samples(database, tmp_path):
    env = Env(database, tmp_path)
    anna = env.faces.create_person("Anna", remote_id="id-anna")
    gone = env.faces.create_person("Usunięty", remote_id="id-gone")
    local_only = env.faces.create_person("Lokalny")
    removed_in_api = _sample_with_embeddings(env, anna.id, synced=True)
    unsent = _sample_with_embeddings(env, anna.id, synced=False)

    snapshot = FaceSync(version=5, identities=[
        FaceSyncIdentity("id-anna", "User", "user-1", "Anna K.", [
            FaceSyncSample("s-new", "Accepted", {"original": np.full(3, 2, np.float32), "low_res": np.ones(3, np.float32)}),
        ]),
        FaceSyncIdentity("id-babcia", "Family", None, "Babcia", [FaceSyncSample("p-1", "Pending", needs_embeddings=True)]),
    ])
    env.face_sync.apply_snapshot(snapshot, MODEL)

    persons = {p.name: p for p in env.faces.list_persons()}
    assert set(persons) == {"Anna K.", "Babcia", "Lokalny"}  # usunięty w API znika, lokalny zostaje
    assert persons["Anna K."].kind is PersonKind.USER and persons["Anna K."].id == anna.id
    remaining = {s.remote_id for s in env.faces.list_samples(anna.id)}
    assert remaining == {"s-new", unsent.remote_id}
    assert removed_in_api.remote_id not in remaining
    assert env.faces_repo.get_sample_by_remote_id("p-1").status is SampleStatus.PENDING
    assert env.faces.known_faces()["Anna K."].shape == (3, 3)  # 2 warianty z API + niewysłane zdjęcie
    assert gone.id not in {p.id for p in env.faces.list_persons()} and local_only.id is not None


def test_new_samples_uploaded_with_existing_vectors(database, tmp_path, api):
    env = Env(database, tmp_path)
    person = env.faces.create_person("Anna", remote_id="id-anna")
    sample = _sample_with_embeddings(env, person.id, synced=False)
    upload = api.post(f"{API}/face-samples").respond(201, json={})

    assert env.face_sync.upload_new_samples(env.connection.new_device_api()) == 1

    request = upload.calls.last.request
    assert b'name="metadata"' in request.content and sample.remote_id.encode() in request.content
    assert env.faces_repo.get_sample(sample.id).synced


@pytest.mark.parametrize("heads", [True, False])
def test_pending_sample_processed_by_station(database, tmp_path, api, heads):
    env = Env(database, tmp_path, heads=heads)
    person = env.faces.create_person("Babcia", remote_id="id-babcia")
    env.faces_repo.add_sample(FaceSample(None, person.id, source="api", remote_id="p-1", status=SampleStatus.PENDING, synced=True))
    image = np.random.default_rng(1).integers(0, 255, (200, 200, 3), dtype=np.uint8)
    api.get(f"{API}/face-samples/p-1/file").respond(200, content=cv2.imencode(".jpg", image)[1].tobytes())
    result = api.post(f"{API}/face-samples/p-1/result").respond(200, json={})

    assert env.face_sync.process_pending(env.connection.new_device_api()) == (1 if heads else 0)

    body = json.loads(result.calls.last.request.content)
    stored = env.faces_repo.get_sample_by_remote_id("p-1")
    if heads:
        assert body["status"] == "Accepted" and body["model"] == MODEL and len(body["embeddings"]) == 7
        assert stored.status is SampleStatus.ACCEPTED and env.faces.known_faces()["Babcia"].shape[0] == 7
    else:
        assert body == {"status": "Rejected", "rejectionReason": "Nie wykryto twarzy na obrazie."}
        assert stored.status is SampleStatus.REJECTED


def test_already_processed_result_counts_as_success(database, tmp_path, api):
    env = Env(database, tmp_path)
    person = env.faces.create_person("Babcia", remote_id="id-babcia")
    env.faces_repo.add_sample(FaceSample(None, person.id, source="api", remote_id="p-1", status=SampleStatus.PENDING, synced=True))
    api.get(f"{API}/face-samples/p-1/file").respond(
        200, content=cv2.imencode(".jpg", np.full((200, 200, 3), 90, np.uint8))[1].tobytes())
    api.post(f"{API}/face-samples/p-1/result").mock(return_value=problem(409, "sample_already_processed"))

    assert env.face_sync.process_pending(env.connection.new_device_api()) == 1
    assert env.faces_repo.get_sample_by_remote_id("p-1").status is SampleStatus.ACCEPTED
