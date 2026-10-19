from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Camera:
    id: str
    name: str
    source: str
    source_type: str = "index"  # "index" (kamera USB) | "url" (RTSP/HTTP/plik)

    @property
    def capture_source(self) -> int | str:
        if self.source_type == "index":
            return int(self.source)
        return self.source

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "source": self.source, "source_type": self.source_type}

    @classmethod
    def from_dict(cls, data: dict) -> "Camera":
        source_type = str(data.get("source_type", "index")).lower()
        if source_type == "camera_index":
            source_type = "index"
        return cls(
            id=str(data["id"]),
            name=str(data.get("name") or data["id"]),
            source=str(data.get("source", "0")).strip(),
            source_type=source_type,
        )
