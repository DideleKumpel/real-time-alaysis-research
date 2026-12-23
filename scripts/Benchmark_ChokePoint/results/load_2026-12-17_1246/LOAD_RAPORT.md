# Test obciążenia — wiele kamer na jednym serwerze

- Data: 2026-12-17T13:19:57 · sprzęt: Windows-10-10.0.26300-SP0 · AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD · 12 wątków CPU · GPU: NVIDIA GeForce RTX 5070 Ti
- Kamery: [1, 2, 4, 8] · limit analizy: 10 kl./s na kamerę (ANALYSIS_MAX_FPS) · kamera nadaje 30 kl./s
- Przebiegi: 3 · czułość 3
- Silnik: PyTorch + OpenCV (jak w aplikacji)

## yolo26m-night + SFace

Model YOLO dla klatek nocnych: `yolo26m-night` (ten sam co w dzień).

**Dzień:** pełne tempo analizy (≥ 95% tempa przy 1 kamerze, czyli ≥ 8.6 kl./s) utrzymane do **4 kamer**.

| Kamery | kl./s na kamerę | min. kamera | łącznie kl./s | pominięte [%] | analiza p95 [ms] | CPU [%] | GPU [%] | RAM procesu, maks. [MB] | pamięć karty, maks. [MB] | F1 alarmów [%] | czas do rozpoznania [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.1 ± 0.0 | 9.1 ± 0.0 | 9.1 ± 0.0 | 69.8 ± 0.1 | 38 ± 4 | 10 ± 4 | 9 ± 1 | 2297 ± 44 | 2045 ± 133 | 78.0 ± 2.6 | 0.37 ± 0.34 |
| 2 | 9.0 ± 0.0 | 9.0 ± 0.0 | 18.1 ± 0.1 | 69.9 ± 0.1 | 56 ± 9 | 12 ± 2 | 14 ± 1 | 2289 ± 63 | 2050 ± 130 | 80.0 ± 3.3 | 0.35 ± 0.14 |
| 4 | 9.0 ± 0.1 | 9.0 ± 0.1 | 36.0 ± 0.2 | 70.0 ± 0.2 | 110 ± 12 | 20 ± 3 | 24 ± 1 | 2307 ± 56 | 2069 ± 134 | 80.7 ± 4.6 | 0.40 ± 0.11 |
| 8 | 6.3 ± 0.1 | 5.6 ± 0.1 | 50.4 ± 0.8 | 79.0 ± 0.3 | 241 ± 4 | 29 ± 9 | 31 ± 1 | 2346 ± 47 | 2113 ± 5 | 76.6 ± 2.0 | 0.49 ± 0.07 |

**Noc (symulacja):** pełne tempo analizy (≥ 95% tempa przy 1 kamerze, czyli ≥ 8.6 kl./s) utrzymane do **4 kamer**.

| Kamery | kl./s na kamerę | min. kamera | łącznie kl./s | pominięte [%] | analiza p95 [ms] | CPU [%] | GPU [%] | RAM procesu, maks. [MB] | pamięć karty, maks. [MB] | F1 alarmów [%] | czas do rozpoznania [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.0 ± 0.0 | 9.0 ± 0.0 | 9.0 ± 0.0 | 69.9 ± 0.1 | 41 ± 6 | 9 ± 3 | 8 ± 1 | 2324 ± 47 | 2111 ± 7 | 75.0 ± 0.0 | 1.17 ± 0.38 |
| 2 | 9.0 ± 0.0 | 9.0 ± 0.0 | 18.1 ± 0.0 | 69.9 ± 0.0 | 56 ± 8 | 12 ± 1 | 14 ± 1 | 2327 ± 46 | 2111 ± 7 | 75.0 ± 0.0 | 0.96 ± 0.18 |
| 4 | 9.0 ± 0.0 | 9.0 ± 0.0 | 36.0 ± 0.1 | 70.0 ± 0.1 | 106 ± 19 | 18 ± 1 | 24 ± 0 | 2333 ± 47 | 2110 ± 10 | 75.0 ± 0.0 | 1.30 ± 0.32 |
| 8 | 6.4 ± 0.1 | 5.7 ± 0.1 | 51.0 ± 0.5 | 78.8 ± 0.2 | 238 ± 6 | 22 ± 2 | 31 ± 2 | 2358 ± 48 | 2120 ± 9 | 69.9 ± 2.5 | 1.40 ± 0.26 |

> Uwaga: symulator nie zdążył odczytać z dysku 113 klatek (wolny dysk). To nie jest wina pipeline'u, ale wyniki mogą być lekko zaniżone.

## Wykresy

![L1_fps_per_camera](charts/L1_fps_per_camera.png)
![L2_total_fps](charts/L2_total_fps.png)
![L3_latency_p95](charts/L3_latency_p95.png)
![L4_skipped](charts/L4_skipped.png)
![L5_cpu](charts/L5_cpu.png)
![L6_gpu](charts/L6_gpu.png)
![L7_event_f1](charts/L7_event_f1.png)
![L8_time_to_recognition](charts/L8_time_to_recognition.png)

## Jak czytać

- **kl./s na kamerę** — ile klatek na sekundę faktycznie przeanalizowano dla jednej kamery. Aplikacja ogranicza to do 10; spadek poniżej oznacza, że serwer nie nadąża.
- **pominięte** — klatki z kamery, których analiza nie zdążyła wziąć (bierze zawsze najnowszą). Przy 30 kl./s i limicie 10 kl./s minimum to ok. 67%.
- **analiza p95** — czas wywołania `MonitoringPipeline.analyze`, łącznie z czekaniem na wspólną blokadę YOLO/DeepFace.
- **F1 alarmów** — jak w benchmarku jakości, ale tylko z klatek, które serwer zdążył przeanalizować. Pokazuje, czy przy wielu kamerach system nadal poprawnie rozpoznaje domowników i obcych.
- **pełne tempo** — tempo na kamerę wynosi co najmniej 95% tempa zmierzonego przy 1 kamerze. Ogranicznik aplikacji daje przy 1 kamerze ok. 9 kl./s (nie 10), więc to on jest punktem odniesienia.
- **RAM procesu** — pamięć całego procesu testu (wszystkie kamery, modele YOLO i SFace, bufory klatek), czyli tyle, ile zajmowałby serwer aplikacji. **Pamięć karty** dotyczy całej karty, łącznie z innymi programami.
