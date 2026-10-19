from __future__ import annotations

from datetime import datetime
from typing import Protocol

from app.models.user import User, UserRole
from app.repositories.database import Database


class UserRepository(Protocol):
    def count(self) -> int: ...
    def count_admins(self) -> int: ...
    def list(self) -> list[User]: ...
    def get(self, user_id: int) -> User | None: ...
    def get_by_login(self, login: str) -> User | None: ...
    def add(self, user: User) -> User: ...
    def update(self, user: User) -> None: ...
    def delete(self, user_id: int) -> None: ...


class SqliteUserRepository:
    def __init__(self, database: Database):
        self.db = database

    @staticmethod
    def _from_row(row) -> User:
        return User(
            id=row["id"],
            login=row["login"],
            email=row["email"],
            first_name=row["first_name"],
            last_name=row["last_name"],
            role=UserRole(row["role"]),
            is_active=bool(row["is_active"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            password_hash=row["password_hash"],
        )

    def count(self) -> int:
        return int(self.db.query_one("SELECT COUNT(*) FROM users")[0])

    def count_admins(self) -> int:
        row = self.db.query_one("SELECT COUNT(*) FROM users WHERE role = ? AND is_active = 1", (UserRole.ADMIN.value,))
        return int(row[0])

    def list(self) -> list[User]:
        rows = self.db.query("SELECT * FROM users ORDER BY role, last_name COLLATE NOCASE, first_name COLLATE NOCASE")
        return [self._from_row(row) for row in rows]

    def get(self, user_id: int) -> User | None:
        row = self.db.query_one("SELECT * FROM users WHERE id = ?", (user_id,))
        return self._from_row(row) if row else None

    def get_by_login(self, login: str) -> User | None:
        row = self.db.query_one("SELECT * FROM users WHERE login = ?", (login,))
        return self._from_row(row) if row else None

    def add(self, user: User) -> User:
        cursor = self.db.execute(
            """INSERT INTO users (login, email, first_name, last_name, password_hash, role, is_active, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                user.login,
                user.email,
                user.first_name,
                user.last_name,
                user.password_hash,
                user.role.value,
                int(user.is_active),
                user.created_at.isoformat(),
            ),
        )
        user.id = cursor.lastrowid
        return user

    def update(self, user: User) -> None:
        self.db.execute(
            """UPDATE users SET email = ?, first_name = ?, last_name = ?, password_hash = ?, role = ?, is_active = ?
               WHERE id = ?""",
            (user.email, user.first_name, user.last_name, user.password_hash, user.role.value, int(user.is_active), user.id),
        )

    def delete(self, user_id: int) -> None:
        self.db.execute("DELETE FROM users WHERE id = ?", (user_id,))
