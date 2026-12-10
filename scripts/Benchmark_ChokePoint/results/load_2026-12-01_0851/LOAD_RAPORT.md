# Test obciążenia — wiele kamer na jednym serwerze

- Data: 2026-12-01T09:25:19 · sprzęt: Windows-10-10.0.26200-SP0 · AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD · 12 wątków CPU · GPU: NVIDIA GeForce RTX 5070 Ti
- Kamery: [1, 2, 4, 8] · limit analizy: 10 kl./s na kamerę (ANALYSIS_MAX_FPS) · kamera nadaje 30 kl./s
- Przebiegi: 3 · czułość 3
- Silnik: PyTorch + OpenCV (jak w aplikacji)

## desktop/yolo26m + SFace

Model YOLO dla klatek nocnych: `yolo26m-night`.

**Dzień:** pełne tempo analizy (≥ 95% tempa przy 1 kamerze, czyli ≥ 8.6 kl./s) utrzymane do **4 kamer**.

| Kamery | kl./s na kamerę | min. kamera | łącznie kl./s | pominięte [%] | analiza p95 [ms] | CPU [%] | GPU [%] | RAM procesu, maks. [MB] | pamięć karty, maks. [MB] | F1 alarmów [%] | czas do rozpoznania [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.0 ± 0.0 | 9.0 ± 0.0 | 9.0 ± 0.0 | 69.9 ± 0.0 | 32 ± 0 | 9 ± 0 | 8 ± 1 | 2311 ± 43 | 2953 ± 180 | 84.9 ± 3.5 | 0.36 ± 0.27 |
| 2 | 9.0 ± 0.0 | 9.0 ± 0.0 | 18.1 ± 0.0 | 69.9 ± 0.0 | 50 ± 8 | 11 ± 1 | 14 ± 2 | 2302 ± 63 | 2957 ± 177 | 81.5 ± 3.2 | 0.37 ± 0.10 |
| 4 | 9.0 ± 0.0 | 9.0 ± 0.0 | 35.9 ± 0.1 | 70.1 ± 0.1 | 96 ± 19 | 19 ± 1 | 24 ± 1 | 2320 ± 56 | 3120 ± 222 | 83.1 ± 3.0 | 0.37 ± 0.07 |
| 8 | 6.6 ± 0.1 | 6.0 ± 0.1 | 53.0 ± 1.0 | 77.9 ± 0.4 | 233 ± 4 | 25 ± 1 | 33 ± 1 | 2358 ± 48 | 3092 ± 48 | 76.8 ± 2.2 | 0.44 ± 0.07 |

**Noc (symulacja):** pełne tempo analizy (≥ 95% tempa przy 1 kamerze, czyli ≥ 8.6 kl./s) utrzymane do **4 kamer**.

| Kamery | kl./s na kamerę | min. kamera | łącznie kl./s | pominięte [%] | analiza p95 [ms] | CPU [%] | GPU [%] | RAM procesu, maks. [MB] | pamięć karty, maks. [MB] | F1 alarmów [%] | czas do rozpoznania [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.0 ± 0.0 | 9.0 ± 0.0 | 9.0 ± 0.0 | 69.9 ± 0.0 | 32 ± 0 | 8 ± 0 | 8 ± 2 | 2338 ± 46 | 3089 ± 50 | 75.6 ± 1.1 | 1.04 ± 0.64 |
| 2 | 9.0 ± 0.0 | 9.0 ± 0.0 | 18.1 ± 0.0 | 69.9 ± 0.0 | 51 ± 8 | 11 ± 1 | 15 ± 1 | 2341 ± 47 | 3115 ± 77 | 75.3 ± 0.5 | 0.92 ± 0.48 |
| 4 | 9.0 ± 0.0 | 9.0 ± 0.0 | 36.1 ± 0.0 | 69.9 ± 0.0 | 75 ± 18 | 17 ± 1 | 25 ± 1 | 2347 ± 46 | 3074 ± 76 | 75.4 ± 1.4 | 1.19 ± 0.42 |
| 8 | 7.1 ± 0.1 | 6.6 ± 0.1 | 57.0 ± 0.9 | 76.2 ± 0.4 | 228 ± 3 | 23 ± 1 | 37 ± 1 | 2371 ± 47 | 3074 ± 76 | 65.4 ± 4.3 | 1.25 ± 0.18 |

> Uwaga: symulator nie zdążył odczytać z dysku 21 klatek (wolny dysk). To nie jest wina pipeline'u, ale wyniki mogą być lekko zaniżone.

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
