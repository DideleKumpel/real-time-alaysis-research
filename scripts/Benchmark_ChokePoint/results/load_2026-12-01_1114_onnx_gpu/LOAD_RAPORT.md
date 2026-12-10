# Test obciążenia — wiele kamer na jednym serwerze

- Data: 2026-12-01T11:47:27 · sprzęt: Windows-10-10.0.26200-SP0 · AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD · 12 wątków CPU · GPU: NVIDIA GeForce RTX 5070 Ti
- Kamery: [1, 2, 4, 8] · limit analizy: 10 kl./s na kamerę (ANALYSIS_MAX_FPS) · kamera nadaje 30 kl./s
- Przebiegi: 3 · czułość 3
- Silnik: ONNX Runtime na GPU (YOLO i SFace)

## desktop/yolo26m + SFace

Model YOLO dla klatek nocnych: `yolo26m-night`.

**Dzień:** pełne tempo analizy (≥ 95% tempa przy 1 kamerze, czyli ≥ 8.6 kl./s) utrzymane do **8 kamer**.

| Kamery | kl./s na kamerę | min. kamera | łącznie kl./s | pominięte [%] | analiza p95 [ms] | CPU [%] | GPU [%] | RAM procesu, maks. [MB] | pamięć karty, maks. [MB] | F1 alarmów [%] | czas do rozpoznania [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.0 ± 0.0 | 9.0 ± 0.0 | 9.0 ± 0.0 | 69.9 ± 0.0 | 15 ± 1 | 11 ± 2 | 9 ± 1 | 2654 ± 5 | 6006 ± 141 | 83.3 ± 4.9 | 0.36 ± 0.24 |
| 2 | 9.0 ± 0.0 | 9.0 ± 0.0 | 18.0 ± 0.0 | 69.9 ± 0.0 | 18 ± 7 | 12 ± 1 | 14 ± 1 | 2649 ± 19 | 6001 ± 147 | 81.8 ± 3.9 | 0.39 ± 0.10 |
| 4 | 9.0 ± 0.0 | 9.0 ± 0.0 | 36.1 ± 0.0 | 69.9 ± 0.0 | 37 ± 5 | 16 ± 1 | 23 ± 1 | 2657 ± 15 | 6002 ± 140 | 83.6 ± 3.9 | 0.37 ± 0.11 |
| 8 | 9.0 ± 0.0 | 9.0 ± 0.0 | 72.2 ± 0.0 | 69.9 ± 0.0 | 85 ± 1 | 27 ± 1 | 41 ± 2 | 2678 ± 4 | 6025 ± 132 | 86.2 ± 2.4 | 0.36 ± 0.07 |

**Noc (symulacja):** pełne tempo analizy (≥ 95% tempa przy 1 kamerze, czyli ≥ 8.6 kl./s) utrzymane do **8 kamer**.

| Kamery | kl./s na kamerę | min. kamera | łącznie kl./s | pominięte [%] | analiza p95 [ms] | CPU [%] | GPU [%] | RAM procesu, maks. [MB] | pamięć karty, maks. [MB] | F1 alarmów [%] | czas do rozpoznania [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.0 ± 0.0 | 9.0 ± 0.0 | 9.0 ± 0.0 | 69.9 ± 0.0 | 15 ± 1 | 8 ± 0 | 8 ± 2 | 2658 ± 1 | 5977 ± 56 | 72.8 ± 3.8 | 0.98 ± 0.57 |
| 2 | 9.0 ± 0.0 | 9.0 ± 0.0 | 18.0 ± 0.0 | 69.9 ± 0.0 | 21 ± 6 | 10 ± 0 | 14 ± 2 | 2661 ± 1 | 5970 ± 47 | 73.9 ± 0.9 | 0.88 ± 0.34 |
| 4 | 9.0 ± 0.0 | 9.0 ± 0.0 | 36.1 ± 0.0 | 69.9 ± 0.0 | 36 ± 8 | 14 ± 1 | 22 ± 1 | 2666 ± 2 | 5973 ± 43 | 75.4 ± 1.1 | 1.17 ± 0.12 |
| 8 | 9.0 ± 0.0 | 9.0 ± 0.0 | 72.3 ± 0.0 | 69.9 ± 0.0 | 80 ± 4 | 24 ± 2 | 41 ± 2 | 2681 ± 1 | 6024 ± 120 | 74.1 ± 0.5 | 1.34 ± 0.34 |

> Uwaga: symulator nie zdążył odczytać z dysku 72 klatek (wolny dysk). To nie jest wina pipeline'u, ale wyniki mogą być lekko zaniżone.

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
