from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def open_path(path: str | Path) -> None:
    """Otwiera plik/folder domyślną aplikacją systemu (np. odtwarzaczem wideo)."""
    path = str(path)
    if sys.platform.startswith("win"):
        os.startfile(path)  # noqa: S606 — świadome otwarcie lokalnego pliku
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


def reveal_in_folder(path: str | Path) -> None:
    """Pokazuje plik w eksploratorze plików."""
    path = Path(path)
    if sys.platform.startswith("win") and path.exists():
        subprocess.Popen(["explorer", "/select,", str(path)])
    else:
        open_path(path.parent)
