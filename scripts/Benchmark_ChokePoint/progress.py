"""Postęp w konsoli: licznik, procent, czas, szacowany koniec i sygnał „nadal pracuję”.

    for x in track(items, "osadzanie ArcFace"):  ...
    with Heartbeat("test obciążenia", lambda: f"{n} klatek"):  ...

Co `every` sekund drukuje linię z godziną, np.
    [05:41:12] osadzanie ArcFace 120/800 (15%) · 2:01 · zostało ~11:20 · 1,0/s
Jeśli przez `stall` sekund nie ma postępu, wątek w tle drukuje „… bez postępu od 95 s” —
widać wtedy, że skrypt wisi (albo jeden krok trwa długo, np. pobieranie wag).
"""
from __future__ import annotations

import sys
import threading
import time
from datetime import datetime

EVERY_S = 20.0
STALL_S = 60.0


def stamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def fmt(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def say(msg: str) -> None:
    print(f"[{stamp()}] {msg}", flush=True)


class Progress:
    def __init__(self, label: str, total: int | None = None, every: float = EVERY_S, stall: float = STALL_S):
        self.label, self.total, self.every, self.stall = label, total, every, stall
        self.i = 0
        self.t0 = self.last_print = self.last_step = time.perf_counter()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._watch = threading.Thread(target=self._watchdog, daemon=True)
        self._watch.start()

    def _line(self, now: float) -> str:
        el = now - self.t0
        rate = self.i / el if el > 0 else 0.0
        if self.total:
            pct = 100 * self.i / self.total
            eta = (self.total - self.i) / rate if rate > 0 else float("nan")
            eta_s = fmt(eta) if eta == eta else "?"
            return f"{self.label} {self.i}/{self.total} ({pct:.0f}%) · {fmt(el)} · zostało ~{eta_s} · {rate:.2f}/s"
        return f"{self.label} {self.i} · {fmt(el)} · {rate:.2f}/s"

    def step(self, n: int = 1) -> None:
        with self._lock:
            self.i += n
            now = time.perf_counter()
            self.last_step = now
            if now - self.last_print >= self.every:
                self.last_print = now
                say(self._line(now))

    def _watchdog(self) -> None:
        while not self._stop.wait(5.0):
            with self._lock:
                now = time.perf_counter()
                idle = now - self.last_step
                if idle >= self.stall and now - self.last_print >= self.stall:
                    self.last_print = now
                    say(f"{self._line(now)} · bez postępu od {idle:.0f} s (pracuje nad jednym elementem)")

    def close(self) -> None:
        self._stop.set()
        now = time.perf_counter()
        if now - self.t0 >= 2.0:  # krótkich pętli nie zaśmiecamy
            say(f"{self.label}: gotowe {self.i}{'/' + str(self.total) if self.total else ''} w {fmt(now - self.t0)}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def track(iterable, label: str, total: int | None = None, every: float = EVERY_S):
    if total is None:
        try:
            total = len(iterable)
        except TypeError:
            total = None
    p = Progress(label, total, every)
    try:
        for x in iterable:
            yield x
            p.step()
    finally:
        p.close()


class Heartbeat:
    """Dla kroków bez pętli (np. test obciążenia trwający N sekund): co `every` s drukuje status()."""

    def __init__(self, label: str, status=lambda: "", every: float = EVERY_S, total_s: float | None = None):
        self.label, self.status, self.every, self.total_s = label, status, every, total_s
        self._stop = threading.Event()
        self.t0 = time.perf_counter()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self.every):
            el = time.perf_counter() - self.t0
            rest = f" / ~{fmt(self.total_s)}" if self.total_s else ""
            try:
                st = self.status()
            except Exception as exc:  # noqa: BLE001 — status nie może zabić testu
                st = f"(status niedostępny: {exc})"
            say(f"{self.label} · {fmt(el)}{rest} · {st}")

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
