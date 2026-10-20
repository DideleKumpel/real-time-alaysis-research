"""„Faststart” MP4 bez ffmpeg: przeniesienie indeksu `moov` przed dane (`mdat`), bez ponownego kodowania.

OpenCV zapisuje `moov` na końcu pliku, więc odtwarzacz na telefonie musiałby najpierw pobrać koniec nagrania.
Po przeniesieniu odtwarzanie przez podpisany URL (HTTP Range) startuje od pierwszych kilobajtów.
Offsety fragmentów w tabelach `stco`/`co64` przesuwamy o rozmiar `moov` (tak jak `qt-faststart`).
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

# Atomy-kontenery na drodze do tabel offsetów: moov/trak/mdia/minf/stbl/(stco|co64).
CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf", b"udta"}
COPY_CHUNK = 1024 * 1024


class Mp4Error(Exception):
    """Plik nie wygląda na poprawny MP4 albo ma nieobsługiwaną strukturę — zostawiamy go bez zmian."""


def _top_level_atoms(path: Path) -> list[tuple[bytes, int, int]]:
    """(typ, początek, rozmiar) atomów najwyższego poziomu."""
    atoms = []
    total = path.stat().st_size
    with path.open("rb") as file:
        position = 0
        while position < total:
            file.seek(position)
            header = file.read(8)
            if len(header) < 8:
                raise Mp4Error("Ucięty nagłówek atomu")
            size, kind = struct.unpack(">I4s", header)
            if size == 1:
                size = struct.unpack(">Q", file.read(8))[0]
            elif size == 0:
                size = total - position
            if size < 8 or position + size > total:
                raise Mp4Error(f"Niepoprawny rozmiar atomu {kind!r}")
            atoms.append((kind, position, size))
            position += size
    return atoms


def _shift_chunk_offsets(data: bytearray, start: int, end: int, delta: int) -> None:
    """Przesuwa offsety w każdym `stco`/`co64` wewnątrz zakresu `data[start:end]` (rekurencyjnie po kontenerach)."""
    position = start
    while position + 8 <= end:
        size, kind = struct.unpack_from(">I4s", data, position)
        header = 8
        if size == 1:
            size = struct.unpack_from(">Q", data, position + 8)[0]
            header = 16
        if size < header or position + size > end:
            raise Mp4Error(f"Niepoprawny atom {kind!r} w moov")
        body = position + header
        if kind in CONTAINERS:
            _shift_chunk_offsets(data, body, position + size, delta)
        elif kind == b"stco":
            count = struct.unpack_from(">I", data, body + 4)[0]
            for i in range(count):
                offset = body + 8 + i * 4
                value = struct.unpack_from(">I", data, offset)[0] + delta
                if value > 0xFFFF_FFFF:
                    raise Mp4Error("Offset nie mieści się w stco (plik > 4 GB)")
                struct.pack_into(">I", data, offset, value)
        elif kind == b"co64":
            count = struct.unpack_from(">I", data, body + 4)[0]
            for i in range(count):
                offset = body + 8 + i * 8
                struct.pack_into(">Q", data, offset, struct.unpack_from(">Q", data, offset)[0] + delta)
        position += size


def is_faststart(path: str | Path) -> bool:
    kinds = [kind for kind, _, _ in _top_level_atoms(Path(path))]
    return b"moov" in kinds and (b"mdat" not in kinds or kinds.index(b"moov") < kinds.index(b"mdat"))


def faststart_in_place(path: str | Path) -> bool:
    """Przenosi `moov` przed `mdat`. Zwraca True, jeśli plik zmieniono (False: już był w tej postaci).

    Zapis do pliku tymczasowego i podmiana — przerwanie w trakcie nie uszkadza nagrania.
    """
    path = Path(path)
    atoms = _top_level_atoms(path)
    kinds = [kind for kind, _, _ in atoms]
    if b"moov" not in kinds or b"mdat" not in kinds:
        raise Mp4Error("Brak atomu moov lub mdat")
    moov_index, mdat_index = kinds.index(b"moov"), kinds.index(b"mdat")
    if moov_index < mdat_index:
        return False

    _, moov_start, moov_size = atoms[moov_index]
    with path.open("rb") as file:
        file.seek(moov_start)
        moov = bytearray(file.read(moov_size))
    header = 16 if struct.unpack_from(">I", moov, 0)[0] == 1 else 8
    _shift_chunk_offsets(moov, header, len(moov), moov_size)

    temp = path.with_name(path.name + ".faststart.part")
    try:
        with path.open("rb") as source, temp.open("wb") as target:
            for index, (_, start, size) in enumerate(atoms):
                if index == mdat_index:
                    target.write(moov)          # indeks tuż przed danymi
                if index == moov_index:
                    continue
                source.seek(start)
                remaining = size
                while remaining:
                    chunk = source.read(min(COPY_CHUNK, remaining))
                    target.write(chunk)
                    remaining -= len(chunk)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return True
