"""Identyfikatory UUID v7 (RFC 9562) — Python 3.11 nie ma `uuid.uuid7()`.

Desktop nadaje je incydentom i zdjęciom twarzy jeszcze przed wysłaniem do API, dzięki czemu
ponowienie wysyłki nie tworzy duplikatów. Wartości rosną w czasie (także w obrębie jednej
milisekundy — licznik w polu rand_a), więc sortowanie po id = sortowanie po czasie utworzenia.
"""

from __future__ import annotations

import secrets
import threading
import time
import uuid

_lock = threading.Lock()
_last_ms = 0
_counter = 0
_COUNTER_MAX = 0xFFF


def uuid7() -> uuid.UUID:
    global _last_ms, _counter
    with _lock:
        ms = time.time_ns() // 1_000_000
        if ms <= _last_ms:
            ms = _last_ms
            _counter += 1
            if _counter > _COUNTER_MAX:  # przepełnienie licznika: „pożyczamy” kolejną milisekundę
                ms += 1
                _counter = secrets.randbits(11)
        else:
            _counter = secrets.randbits(11)  # losowy start z zapasem na kolejne wartości
        _last_ms = ms

        value = (ms & 0xFFFF_FFFF_FFFF) << 80   # 48 bitów: unix_ts_ms
        value |= 0x7 << 76                       # wersja 7
        value |= _counter << 64                  # 12 bitów: rand_a (licznik)
        value |= 0b10 << 62                      # wariant RFC 9562
        value |= secrets.randbits(62)            # rand_b
    return uuid.UUID(int=value)


def new_id() -> str:
    return str(uuid7())
