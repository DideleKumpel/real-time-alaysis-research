# Test warunków oświetlenia — ChokePoint portal 2 (wejście)

- Data: 2026-11-14T21:37:31
- Sekwencje: P2E_S1_C1.1, P2E_S1_C1.2, P2E_S1_C2.1, P2E_S1_C2.2, P2E_S1_C3.1, P2E_S1_C3.2, P2E_S2_C1.1, P2E_S2_C1.2, P2E_S2_C2.1, P2E_S2_C2.2, P2E_S2_C3.1, P2E_S2_C3.2, P2E_S3_C1.1, P2E_S3_C1.2, P2E_S3_C2.1, P2E_S3_C2.2, P2E_S3_C3.1, P2E_S3_C3.2, P2E_S4_C1.1, P2E_S4_C1.2, P2E_S4_C2.1, P2E_S4_C2.2, P2E_S4_C3.1, P2E_S4_C3.2
- Rejestracja domowników: sesja S1 (zawsze oryginalne klatki, bo zdjęcia domowników robi się telefonem w dobrym świetle)
- Testy: sesje S2, S3, S4 w każdym z warunków
- Przebiegi: 1 (ziarna: [2027]) · krok klatek: 15 · czułość: 3
- Sprzęt: Windows-10-10.0.26200-SP0 · AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD · torch 2.2.2+cpu, CUDA: brak (CPU) · tensorflow 2.21.0, GPU dla TF: 0

> ChokePoint jest nagrany w budynku. „Wnętrze” to oryginalne klatki, warunki zewnętrzne i noc są symulowane na tych samych klatkach (`lighting.py`, `night.py`), więc różnice wynikają tylko z oświetlenia.

## Podsumowanie: F1 alarmów w każdych warunkach [%]

| YOLO | Model twarzy | wnętrze (oryginał) | zewnątrz: pełne słońce (symulacja) | zewnątrz: pod słońce (symulacja) | noc IR (symulacja) |
|---|---|---|---|---|---|
| desktop/best | Facenet512 | 55.6 ± 0.0 | 75.5 ± 0.0 | 0.0 ± 0.0 | 65.2 ± 0.0 |

## Wnętrze (oryginał)

| # | YOLO | Model twarzy | F1 alarmów [%] | Obcy wykryci [%] | Fałszywe alarmy [%] | TAR klatek [%] | FAR klatek [%] | Nieczytelne [%] | EER [%] | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | desktop/best | Facenet512 | 55.6 ± 0.0 | 38.5 ± 0.0 | 0.0 ± 0.0 | 38.5 ± 0.0 | 49.3 ± 0.0 | 0.0 ± 0.0 | 40.9 ± 0.0 | 5.6 ± 0.0 |

## Zewnątrz: pełne słońce (symulacja)

| # | YOLO | Model twarzy | F1 alarmów [%] | Obcy wykryci [%] | Fałszywe alarmy [%] | TAR klatek [%] | FAR klatek [%] | Nieczytelne [%] | EER [%] | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | desktop/best | Facenet512 | 75.5 ± 0.0 | 76.9 ± 0.0 | 70.0 ± 0.0 | 12.8 ± 0.0 | 20.7 ± 0.0 | 0.0 ± 0.0 | 55.8 ± 0.0 | 6.7 ± 0.0 |

## Zewnątrz: pod słońce (symulacja)

| # | YOLO | Model twarzy | F1 alarmów [%] | Obcy wykryci [%] | Fałszywe alarmy [%] | TAR klatek [%] | FAR klatek [%] | Nieczytelne [%] | EER [%] | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | desktop/best | Facenet512 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 20.5 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 74.0 ± 0.0 | 5.3 ± 0.0 |

## Noc ir (symulacja)

| # | YOLO | Model twarzy | F1 alarmów [%] | Obcy wykryci [%] | Fałszywe alarmy [%] | TAR klatek [%] | FAR klatek [%] | Nieczytelne [%] | EER [%] | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | desktop/best | Facenet512 | 65.2 ± 0.0 | 57.7 ± 0.0 | 50.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | – | 13.9 ± 0.0 |

## Detekcja (YOLO) w każdych warunkach

| Warunki | YOLO | Recall głowy [%] | Recall osoby [%] | Głowa czytelna ≥60 px [%] | Fałszywe głowy / kl. | ms / kl. |
|---|---|---|---|---|---|---|
| wnętrze (oryginał) | desktop/best | 66.2 ± 0.0 | 25.2 ± 0.0 | 66.2 ± 0.0 | 0.029 ± 0.000 | 81.2 ± 0.0 |
| zewnątrz: pełne słońce (symulacja) | desktop/best | 58.3 ± 0.0 | 36.0 ± 0.0 | 58.3 ± 0.0 | 0.022 ± 0.000 | 72.8 ± 0.0 |
| zewnątrz: pod słońce (symulacja) | desktop/best | 81.3 ± 0.0 | 7.9 ± 0.0 | 81.3 ± 0.0 | 0.036 ± 0.000 | 87.0 ± 0.0 |
| noc IR (symulacja) | desktop/best | 1.4 ± 0.0 | 67.6 ± 0.0 | 1.4 ± 0.0 | 0.000 ± 0.000 | 78.4 ± 0.0 |

## Wykresy

![00_podglad_warunkow](charts/00_podglad_warunkow.jpg)
![01_f1_warunki](charts/01_f1_warunki.png)
![02_f1_zmiana_vs_wnetrze](charts/02_f1_zmiana_vs_wnetrze.png)
![03_tar_warunki](charts/03_tar_warunki.png)
![04_falszywe_alarmy_warunki](charts/04_falszywe_alarmy_warunki.png)
![05_head_recall](charts/05_head_recall.png)
![06_readable_rate](charts/06_readable_rate.png)
![07_f1_slupki](charts/07_f1_slupki.png)

Metryki są liczone tak samo jak w głównym benchmarku (`metrics.py`) — słownik w jego `RAPORT.md`.
