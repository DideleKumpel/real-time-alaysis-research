# Test tłumu — ChokePoint P2E_S5 vs pojedyncze przejścia P2E_S2

- Data: 2026-11-14T21:40:40
- Sekwencje tłumu: P2E_S5_C1.1, P2E_S5_C2.1, P2E_S5_C3.1
- Sekwencje odniesienia: P2E_S2_C1.1, P2E_S2_C1.2, P2E_S2_C2.1, P2E_S2_C2.2, P2E_S2_C3.1, P2E_S2_C3.2
- Rejestracja: P2E_S1_C1.1, P2E_S1_C1.2, P2E_S1_C2.1, P2E_S1_C2.2, P2E_S1_C3.1, P2E_S1_C3.2 · przebiegi: 1 · krok klatek: 15 · limit twarzy na klatkę: 5
- Sprzęt: Windows-10-10.0.26200-SP0 · AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD · torch 2.2.2+cpu, CUDA: brak (CPU) · tensorflow 2.21.0, GPU dla TF: 0

> ChokePoint nie zawiera pozycji oczu dla S5, więc tłum jest oceniany bez etykiet: wariant **mieszany** (zarejestrowanych 10 osób, reszta to obcy — alarm oczekiwany) i **domownicy** (zarejestrowani wszyscy z P2E_S1 — alarm niepożądany, o ile tłum tworzą te same osoby). Konflikt tożsamości = to samo imię na dwóch głowach w jednej klatce (zawsze błąd).

## Warunki: wnętrze (oryginał)

| Zestaw | Galeria | YOLO | Model twarzy | Głowy / kl. | Czytelne / kl. | Odcięte limitem [%] | Domownik [%] | Obcy [%] | Nieczytelna [%] | Konflikty tożsamości [% kl.] | Rozpoznani z galerii [%] | Sekwencje z alarmem [%] | 1. alarm [s] | ms / kl. | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tłum (P2E_S5) | domownicy | desktop/best | Facenet512 | 2.62 ± 0.00 | 2.38 ± 0.00 | 0.8 ± 0.0 | 55.1 ± 0.0 | 35.6 ± 0.0 | 9.3 ± 0.0 | 1.3 ± 0.0 | 12.6 ± 0.0 | 100.0 ± 0.0 | 13.2 ± 0.0 | 230.0 ± 0.0 | 4.3 ± 0.0 |
| tłum (P2E_S5) | mieszany | desktop/best | Facenet512 | 2.62 ± 0.00 | 2.38 ± 0.00 | 0.8 ± 0.0 | 34.7 ± 0.0 | 55.9 ± 0.0 | 9.3 ± 0.0 | 2.7 ± 0.0 | 33.3 ± 0.0 | 100.0 ± 0.0 | 13.2 ± 0.0 | 230.0 ± 0.0 | 4.3 ± 0.0 |
| pojedyncze przejścia (P2E_S2) | domownicy | desktop/best | Facenet512 | 0.85 ± 0.00 | 0.85 ± 0.00 | 0.0 ± 0.0 | 84.0 ± 0.0 | 16.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 13.8 ± 0.0 | 33.3 ± 0.0 | 21.0 ± 0.0 | 161.3 ± 0.0 | 6.2 ± 0.0 |
| pojedyncze przejścia (P2E_S2) | mieszany | desktop/best | Facenet512 | 0.85 ± 0.00 | 0.85 ± 0.00 | 0.0 ± 0.0 | 61.0 ± 0.0 | 39.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 30.0 ± 0.0 | 50.0 ± 0.0 | 20.3 ± 0.0 | 161.3 ± 0.0 | 6.2 ± 0.0 |

## Wykresy

![01_czas_vs_liczba_twarzy](charts/01_czas_vs_liczba_twarzy.png)
![02_statusy_glow](charts/02_statusy_glow.png)
