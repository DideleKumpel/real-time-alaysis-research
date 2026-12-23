# Test obciążenia — wiele kamer na jednym serwerze

- Data: 2026-12-17T14:39:08 · sprzęt: Windows-10-10.0.26300-SP0 · AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD · 12 wątków CPU · GPU: NVIDIA GeForce RTX 5070 Ti
- Kamery: [1, 2, 4, 8] · limit analizy: 10 kl./s na kamerę (ANALYSIS_MAX_FPS) · kamera nadaje 30 kl./s
- Przebiegi: 3 · czułość 3
- Silnik: ONNX Runtime na GPU (YOLO i SFace)

## yolo26m-night + SFace

Model YOLO dla klatek nocnych: `yolo26m-night` (ten sam co w dzień).

**Dzień:** pełne tempo analizy (≥ 95% tempa przy 1 kamerze, czyli ≥ 8.6 kl./s) utrzymane do **8 kamer**.

| Kamery | kl./s na kamerę | min. kamera | łącznie kl./s | pominięte [%] | analiza p95 [ms] | CPU [%] | GPU [%] | RAM procesu, maks. [MB] | pamięć karty, maks. [MB] | F1 alarmów [%] | czas do rozpoznania [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.0 ± 0.0 | 9.0 ± 0.0 | 9.0 ± 0.0 | 69.9 ± 0.0 | 14 ± 0 | 7 ± 0 | 8 ± 0 | 2835 ± 7 | 3033 ± 15 | 81.0 ± 5.2 | 0.37 ± 0.33 |
| 2 | 9.0 ± 0.0 | 9.0 ± 0.0 | 18.0 ± 0.0 | 69.9 ± 0.0 | 17 ± 6 | 9 ± 1 | 13 ± 0 | 2831 ± 19 | 3038 ± 37 | 78.0 ± 4.1 | 0.35 ± 0.15 |
| 4 | 9.0 ± 0.0 | 9.0 ± 0.0 | 36.1 ± 0.0 | 69.9 ± 0.0 | 40 ± 4 | 15 ± 2 | 22 ± 1 | 2840 ± 14 | 3069 ± 48 | 81.9 ± 3.9 | 0.40 ± 0.10 |
| 8 | 9.0 ± 0.0 | 9.0 ± 0.0 | 72.2 ± 0.0 | 69.9 ± 0.0 | 78 ± 4 | 24 ± 1 | 40 ± 0 | 2862 ± 3 | 3062 ± 40 | 84.5 ± 2.3 | 0.39 ± 0.05 |

**Noc (symulacja):** pełne tempo analizy (≥ 95% tempa przy 1 kamerze, czyli ≥ 8.6 kl./s) utrzymane do **8 kamer**.

| Kamery | kl./s na kamerę | min. kamera | łącznie kl./s | pominięte [%] | analiza p95 [ms] | CPU [%] | GPU [%] | RAM procesu, maks. [MB] | pamięć karty, maks. [MB] | F1 alarmów [%] | czas do rozpoznania [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.0 ± 0.0 | 9.0 ± 0.0 | 9.0 ± 0.0 | 69.9 ± 0.0 | 14 ± 0 | 7 ± 0 | 7 ± 0 | 2841 ± 1 | 3047 ± 32 | 75.0 ± 0.0 | 1.04 ± 0.62 |
| 2 | 9.0 ± 0.0 | 9.0 ± 0.0 | 18.0 ± 0.0 | 69.9 ± 0.0 | 17 ± 6 | 9 ± 0 | 13 ± 1 | 2843 ± 1 | 3047 ± 32 | 75.0 ± 0.0 | 1.64 ± 0.65 |
| 4 | 9.0 ± 0.0 | 9.0 ± 0.0 | 36.1 ± 0.0 | 69.9 ± 0.0 | 38 ± 6 | 13 ± 0 | 22 ± 1 | 2850 ± 2 | 3047 ± 32 | 75.0 ± 0.0 | 1.26 ± 0.27 |
| 8 | 9.0 ± 0.0 | 9.0 ± 0.0 | 72.3 ± 0.0 | 69.9 ± 0.0 | 80 ± 2 | 21 ± 0 | 40 ± 0 | 2863 ± 1 | 3047 ± 32 | 75.0 ± 0.0 | 1.39 ± 0.22 |

> Uwaga: symulator nie zdążył odczytać z dysku 8 klatek (wolny dysk). To nie jest wina pipeline'u, ale wyniki mogą być lekko zaniżone.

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
