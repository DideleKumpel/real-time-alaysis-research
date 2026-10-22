"""Odpowiedzi API jako dataclassy (mapowanie z JSON w jednym miejscu)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from app.models.user import Invitation, Member, User, UserRole


def parse_datetime(value: str | None) -> datetime | None:
    """ISO 8601 z API (UTC, z „Z”) → datetime w lokalnej strefie czasowej (do wyświetlania)."""
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.astimezone().replace(tzinfo=None)


@dataclass(frozen=True)
class FamilyRef:
    id: str
    name: str
    role: UserRole

    @classmethod
    def from_json(cls, data: dict) -> "FamilyRef":
        return cls(id=data["id"], name=data["name"], role=UserRole(data["role"]))


@dataclass(frozen=True)
class MeDto:
    id: str
    email: str
    first_name: str
    last_name: str
    families: list[FamilyRef]

    @classmethod
    def from_json(cls, data: dict) -> "MeDto":
        return cls(
            id=data["id"],
            email=data["email"],
            first_name=data["firstName"],
            last_name=data["lastName"],
            families=[FamilyRef.from_json(f) for f in data.get("families", [])],
        )

    def family(self, family_id: str) -> FamilyRef | None:
        return next((f for f in self.families if f.id == family_id), None)

    def as_user(self, family: FamilyRef) -> User:
        return User(id=self.id, email=self.email, first_name=self.first_name, last_name=self.last_name,
                    role=family.role, family_id=family.id)


@dataclass(frozen=True)
class PairResult:
    device_id: str
    family_id: str
    name: str
    api_key: str

    @classmethod
    def from_json(cls, data: dict) -> "PairResult":
        return cls(device_id=data["deviceId"], family_id=data["familyId"], name=data["name"], api_key=data["apiKey"])


@dataclass(frozen=True)
class DeviceInfo:
    device_id: str
    name: str
    family_id: str
    family_name: str
    face_data_version: int

    @classmethod
    def from_json(cls, data: dict) -> "DeviceInfo":
        return cls(
            device_id=data["deviceId"],
            name=data["name"],
            family_id=data["family"]["id"],
            family_name=data["family"]["name"],
            face_data_version=data["faceDataVersion"],
        )


@dataclass(frozen=True)
class FaceIdentityDto:
    id: str
    kind: str  # "User" | "Family"
    user_id: str | None
    display_name: str

    @classmethod
    def from_json(cls, data: dict) -> "FaceIdentityDto":
        return cls(id=data["id"], kind=data["kind"], user_id=data.get("userId"), display_name=data["displayName"])


@dataclass
class FaceSyncSample:
    id: str
    status: str  # "Accepted" | "Pending"
    embeddings: dict[str, np.ndarray] = field(default_factory=dict)
    needs_embeddings: bool = False


@dataclass
class FaceSyncIdentity:
    id: str
    kind: str
    user_id: str | None
    display_name: str
    samples: list[FaceSyncSample]


@dataclass
class FaceSync:
    version: int
    identities: list[FaceSyncIdentity]

    @classmethod
    def from_json(cls, data: dict) -> "FaceSync":
        identities = []
        for identity in data["identities"]:
            samples = [
                FaceSyncSample(
                    id=sample["id"],
                    status=sample["status"],
                    embeddings={e["variant"]: np.asarray(e["vector"], dtype=np.float32) for e in sample["embeddings"]},
                    needs_embeddings=sample["needsEmbeddings"],
                )
                for sample in identity["samples"]
            ]
            identities.append(FaceSyncIdentity(identity["id"], identity["kind"], identity.get("userId"),
                                               identity["displayName"], samples))
        return cls(version=data["version"], identities=identities)


def parse_member(data: dict) -> Member:
    return Member(
        user_id=data["userId"],
        email=data["email"],
        first_name=data["firstName"],
        last_name=data["lastName"],
        role=UserRole(data["role"]),
        joined_at=parse_datetime(data["joinedAt"]),
        notifications_enabled=data["notificationsEnabled"],
        has_face_profile=data["hasFaceProfile"],
        email_confirmed=data.get("emailConfirmed", True),
    )


def parse_invitation(data: dict) -> Invitation:
    return Invitation(
        id=data["id"],
        code=data["code"],
        role=UserRole(data["role"]),
        email=data.get("email"),
        expires_at=parse_datetime(data["expiresAt"]),
    )


@dataclass(frozen=True)
class FamilyDetails:
    id: str
    name: str
    role: UserRole
    members_count: int
    devices_count: int
    created_at: datetime | None

    @classmethod
    def from_json(cls, data: dict) -> "FamilyDetails":
        return cls(id=data["id"], name=data["name"], role=UserRole(data["role"]), members_count=data["membersCount"],
                   devices_count=data["devicesCount"], created_at=parse_datetime(data.get("createdAt")))


@dataclass(frozen=True)
class DeviceSummary:
    """Stacja rodziny widziana przez administratora (`GET /families/{id}/devices`)."""

    id: str
    name: str
    last_seen_at: datetime | None
    app_version: str | None
    revoked_at: datetime | None
    is_online: bool
    created_at: datetime | None

    @property
    def is_revoked(self) -> bool:
        return self.revoked_at is not None

    @classmethod
    def from_json(cls, data: dict) -> "DeviceSummary":
        return cls(id=data["id"], name=data["name"], last_seen_at=parse_datetime(data.get("lastSeenAt")),
                   app_version=data.get("appVersion"), revoked_at=parse_datetime(data.get("revokedAt")),
                   is_online=bool(data.get("isOnline")), created_at=parse_datetime(data.get("createdAt")))
