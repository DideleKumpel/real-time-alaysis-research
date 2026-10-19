import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.repositories.database import Database  # noqa: E402


@pytest.fixture
def database():
    db = Database(":memory:")
    yield db
    db.close()
