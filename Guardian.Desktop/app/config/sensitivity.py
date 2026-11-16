"""Poziomy czułości systemu (1 = najmniej alarmów, 5 = najbardziej czujny)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SensitivityProfile:
    level: int
    label: str
    description: str
    threshold_factor: float          # mnożnik progu rozpoznania twarzy (>1 = łatwiej uznać za domownika)
    yolo_confidence: float           # min. pewność detekcji osoby/głowy
    motion_min_area_ratio: float     # min. udział zmienionych pikseli, żeby uznać ruch
    min_suspicious_frames: int       # ile podejrzanych klatek potrzeba do incydentu
    min_unknown_frames: int          # ile klatek z obcą twarzą potrzeba do incydentu "obca osoba"
    # Gdy wszystkie osoby w zdarzeniu zostały choć raz rozpoznane jako domownicy, zdarzenie jest
    # ignorowane, jeśli klatek "domownik" >= ratio * klatek "obcy". None = każda obca twarz alarmuje.
    known_override_ratio: float | None


SENSITIVITY_PROFILES: dict[int, SensitivityProfile] = {
    1: SensitivityProfile(1, "Bardzo niska", "Najmniej fałszywych alarmów. Alarm tylko przy długiej, wyraźnej obecności obcej osoby.",
                          1.20, 0.60, 0.006, 20, 12, 0.25),
    2: SensitivityProfile(2, "Niska", "Tolerancyjne rozpoznawanie domowników, ignoruje krótkie zdarzenia.",
                          1.10, 0.50, 0.004, 12, 8, 0.5),
    3: SensitivityProfile(3, "Średnia", "Domyślna. Zdarzenie jest ignorowane, gdy większość klatek wskazała domownika.",
                          1.00, 0.45, 0.002, 8, 5, 1.0),
    4: SensitivityProfile(4, "Wysoka", "Domownik musi zostać rozpoznany w zdecydowanej większości klatek.",
                          0.95, 0.40, 0.0015, 5, 3, 2.0),
    5: SensitivityProfile(5, "Bardzo wysoka", "Maksymalna czujność — każda obca twarz wywołuje alarm (więcej fałszywych alarmów).",
                          0.90, 0.35, 0.001, 3, 2, None),
}


def get_profile(level: int) -> SensitivityProfile:
    return SENSITIVITY_PROFILES[min(5, max(1, int(level)))]
