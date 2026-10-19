from __future__ import annotations

import hashlib
import hmac
import re
import secrets

from app.models.user import User, UserRole
from app.repositories.user_repository import UserRepository
from core.logger import get_logger

logger = get_logger(__name__)

PBKDF2_ITERATIONS = 240_000
MIN_PASSWORD_LENGTH = 6
LOGIN_PATTERN = re.compile(r"[A-Za-z0-9_.-]{3,32}")
EMAIL_PATTERN = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


class AuthError(Exception):
    """Błąd logowania / walidacji / uprawnień (komunikat dla użytkownika)."""


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algorithm, iterations, salt, expected = stored_hash.split("$")
    except ValueError:
        return False
    if algorithm != "pbkdf2_sha256":
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), int(iterations))
    return hmac.compare_digest(digest.hex(), expected)


def build_user(login: str, email: str, first_name: str, last_name: str, password: str, role: UserRole) -> User:
    """Waliduje dane i tworzy obiekt użytkownika z zahaszowanym hasłem."""
    login, email = login.strip(), email.strip()
    first_name, last_name = first_name.strip(), last_name.strip()

    if not all([login, email, first_name, last_name, password]):
        raise AuthError("Wypełnij wszystkie pola.")
    if not LOGIN_PATTERN.fullmatch(login):
        raise AuthError("Login: 3–32 znaki, litery, cyfry oraz . _ -")
    if not EMAIL_PATTERN.fullmatch(email):
        raise AuthError("Niepoprawny adres e-mail.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise AuthError(f"Hasło musi mieć co najmniej {MIN_PASSWORD_LENGTH} znaków.")

    return User(
        id=None,
        login=login,
        email=email,
        first_name=first_name,
        last_name=last_name,
        role=role,
        password_hash=hash_password(password),
    )


class AuthService:
    """Logowanie i sesja użytkownika aplikacji desktopowej.

    Pierwsze konto zakładane na tym komputerze jest kontem administratora (właściciela).
    Kolejnych członków rodziny dodaje administrator w `UserService`.
    """

    def __init__(self, users: UserRepository):
        self.users = users
        self.current_user: User | None = None

    def has_users(self) -> bool:
        return self.users.count() > 0

    def register_owner(self, login: str, email: str, first_name: str, last_name: str, password: str) -> User:
        if self.has_users():
            raise AuthError("Konto administratora już istnieje — nowych członków rodziny dodaje administrator.")
        user = self.users.add(build_user(login, email, first_name, last_name, password, UserRole.ADMIN))
        logger.info("Utworzono konto administratora: %s", user.login)
        self.current_user = user
        return user

    def login(self, login: str, password: str) -> User:
        user = self.users.get_by_login(login.strip())
        if user is None or not verify_password(password, user.password_hash):
            raise AuthError("Nieprawidłowy login lub hasło.")
        if not user.is_active:
            raise AuthError("Konto jest nieaktywne — skontaktuj się z administratorem.")
        self.current_user = user
        logger.info("Zalogowano: %s", user.login)
        return user

    def logout(self) -> None:
        self.current_user = None

    def require_admin(self) -> User:
        if self.current_user is None or not self.current_user.is_admin:
            raise AuthError("Ta operacja wymaga uprawnień administratora.")
        return self.current_user
