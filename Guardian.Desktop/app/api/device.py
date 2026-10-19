"""Endpointy stacji (`/devices/me/*`) uwierzytelniane kluczem `X-Device-Key` — używane przez wątki w tle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import httpx
import numpy as np

from app.api.client import ApiClient, file_chunks
from app.api.dto import DeviceInfo, FaceSync
from app.api.errors import ApiError, DeviceRevoked

DEVICE_KEY_HEADER = "X-Device-Key"


def embeddings_json(embeddings: Iterable[tuple[str, np.ndarray]]) -> list[dict]:
    return [{"variant": variant, "vector": [float(x) for x in np.asarray(vector, dtype=np.float32)]}
            for variant, vector in embeddings]


class DeviceApi:
    def __init__(self, client: ApiClient, api_key: str):
        self.client = client
        self._headers = {DEVICE_KEY_HEADER: api_key}

    def _call(self, method: str, path: str, *, headers: dict | None = None, **kwargs) -> httpx.Response:
        try:
            return self.client.request(method, f"/devices/me{path}", headers={**self._headers, **(headers or {})}, **kwargs)
        except ApiError as exc:
            if exc.status == 401:
                raise DeviceRevoked(exc.status, exc.code, exc.message) from exc
            raise

    # --- stacja ----------------------------------------------------------------------

    def me(self) -> DeviceInfo:
        return DeviceInfo.from_json(self._call("GET", "").json())

    def heartbeat(self, app_version: str) -> None:
        self._call("PUT", "/heartbeat", json={"appVersion": app_version})

    def put_settings(self, settings: dict) -> None:
        self._call("PUT", "/settings", json=settings)

    def put_cameras(self, cameras: list[dict]) -> None:
        self._call("PUT", "/cameras", json={"cameras": cameras})

    # --- twarze ----------------------------------------------------------------------

    def face_sync(self, version: int | None, model: str) -> FaceSync | None:
        """None = 304 (stacja ma aktualną bazę twarzy)."""
        params = {"model": model} | ({"version": version} if version is not None else {})
        response = self._call("GET", "/face-sync", params=params)
        return None if response.status_code == 304 else FaceSync.from_json(response.json())

    def upload_face_sample(self, sample_id: str, identity_id: str, model: str,
                           embeddings: Iterable[tuple[str, np.ndarray]], image_path: Path) -> None:
        metadata = {"id": sample_id, "identityId": identity_id, "model": model, "embeddings": embeddings_json(embeddings)}
        content_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
        files = {"file": (image_path.name, image_path.read_bytes(), content_type)}
        self._call("POST", "/face-samples", files=files, data={"metadata": json.dumps(metadata)})

    def delete_face_sample(self, sample_id: str) -> None:
        self._call("DELETE", f"/face-samples/{sample_id}")

    def download_face_sample(self, sample_id: str) -> bytes:
        return self._call("GET", f"/face-samples/{sample_id}/file").content

    def accept_face_sample(self, sample_id: str, model: str, embeddings: Iterable[tuple[str, np.ndarray]]) -> None:
        body = {"status": "Accepted", "model": model, "embeddings": embeddings_json(embeddings)}
        self._call("POST", f"/face-samples/{sample_id}/result", json=body)

    def reject_face_sample(self, sample_id: str, reason: str) -> None:
        self._call("POST", f"/face-samples/{sample_id}/result", json={"status": "Rejected", "rejectionReason": reason[:256]})

    def put_embeddings(self, sample_id: str, model: str, embeddings: Iterable[tuple[str, np.ndarray]]) -> None:
        self._call("PUT", f"/face-samples/{sample_id}/embeddings", json={"model": model, "embeddings": embeddings_json(embeddings)})

    # --- incydenty -------------------------------------------------------------------

    def create_incident(self, payload: dict) -> None:
        self._call("POST", "/incidents", json=payload)

    def upload_incident_file(self, incident_id: str, kind: str, path: Path, content_type: str) -> None:
        """`kind`: "video" (video/mp4) albo "thumbnail" (image/jpeg); wysyłka strumieniowa."""
        headers = {"Content-Type": content_type, "Content-Length": str(path.stat().st_size)}
        self._call("PUT", f"/incidents/{incident_id}/{kind}", headers=headers, content=file_chunks(path),
                   timeout=self.client.upload_timeout)

