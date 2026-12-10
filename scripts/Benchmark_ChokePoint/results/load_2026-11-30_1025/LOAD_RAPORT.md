# Test obciążenia — wiele kamer na jednym serwerze

- Data:  · sprzęt: 
- Kamery: [1, 2, 4, 8] · limit analizy: 10 kl./s na kamerę (ANALYSIS_MAX_FPS) · kamera nadaje 30 kl./s
- Przebiegi: 3 · czułość 3
- Silnik: PyTorch + OpenCV (jak w aplikacji)

## desktop/yolo26m + SFace

Model YOLO dla klatek nocnych: `yolo26m-night`.

**Dzień:** pełne tempo analizy (≥ 95% tempa przy 1 kamerze, czyli ≥ 8.6 kl./s) utrzymane do **4 kamer**.

| Kamery | kl./s na kamerę | min. kamera | łącznie kl./s | pominięte [%] | analiza p95 [ms] | CPU [%] | GPU [%] | RAM procesu, maks. [MB] | pamięć karty, maks. [MB] | F1 alarmów [%] | czas do rozpoznania [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.1 ± 0.0 | 9.1 ± 0.0 | 9.1 ± 0.0 | 69.7 ± 0.0 | 43 ± 0 | 18 ± 0 | – | 2243 ± 0 | – | 83.3 ± 0.0 | 0.24 ± 0.00 |
| 2 | 9.1 ± 0.0 | 9.1 ± 0.0 | 18.1 ± 0.0 | 69.8 ± 0.0 | 69 ± 0 | 23 ± 0 | – | 2222 ± 0 | – | 78.7 ± 0.0 | 0.30 ± 0.00 |
| 4 | 8.8 ± 0.0 | 8.8 ± 0.0 | 35.1 ± 0.0 | 70.8 ± 0.0 | 141 ± 0 | 35 ± 0 | – | 2247 ± 0 | – | 81.2 ± 0.0 | 0.44 ± 0.00 |
| 8 | 5.5 ± 0.0 | 4.8 ± 0.0 | 44.4 ± 0.0 | 81.5 ± 0.0 | 289 ± 0 | 38 ± 0 | – | 2289 ± 0 | – | 60.2 ± 0.0 | 0.50 ± 0.00 |

**Noc (symulacja):** pełne tempo analizy (≥ 95% tempa przy 1 kamerze, czyli ≥ 8.6 kl./s) utrzymane do **4 kamer**.

| Kamery | kl./s na kamerę | min. kamera | łącznie kl./s | pominięte [%] | analiza p95 [ms] | CPU [%] | GPU [%] | RAM procesu, maks. [MB] | pamięć karty, maks. [MB] | F1 alarmów [%] | czas do rozpoznania [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.1 ± 0.0 | 9.1 ± 0.0 | 9.1 ± 0.0 | 69.7 ± 0.0 | 44 ± 0 | 21 ± 0 | – | 2270 ± 0 | – | 75.0 ± 0.0 | 1.40 ± 0.00 |
| 2 | 9.1 ± 0.0 | 9.1 ± 0.0 | 18.2 ± 0.0 | 69.7 ± 0.0 | 59 ± 0 | 24 ± 0 | – | 2273 ± 0 | – | 74.4 ± 0.0 | 1.49 ± 0.00 |
| 4 | 8.9 ± 0.0 | 8.9 ± 0.0 | 35.6 ± 0.0 | 70.3 ± 0.0 | 136 ± 0 | 29 ± 0 | – | 2281 ± 0 | – | 75.2 ± 0.0 | 1.21 ± 0.00 |

## Wykresy

![L1_fps_per_camera](charts/L1_fps_per_camera.png)
![L2_total_fps](charts/L2_total_fps.png)
![L3_latency_p95](charts/L3_latency_p95.png)
![L4_skipped](charts/L4_skipped.png)
![L5_cpu](charts/L5_cpu.png)
![L7_event_f1](charts/L7_event_f1.png)
![L8_time_to_recognition](charts/L8_time_to_recognition.png)

## Jak czytać

- **kl./s na kamerę** — ile klatek na sekundę faktycznie przeanalizowano dla jednej kamery. Aplikacja ogranicza to do 10; spadek poniżej oznacza, że serwer nie nadąża.
- **pominięte** — klatki z kamery, których analiza nie zdążyła wziąć (bierze zawsze najnowszą). Przy 30 kl./s i limicie 10 kl./s minimum to ok. 67%.
- **analiza p95** — czas wywołania `MonitoringPipeline.analyze`, łącznie z czekaniem na wspólną blokadę YOLO/DeepFace.
- **F1 alarmów** — jak w benchmarku jakości, ale tylko z klatek, które serwer zdążył przeanalizować. Pokazuje, czy przy wielu kamerach system nadal poprawnie rozpoznaje domowników i obcych.
- **pełne tempo** — tempo na kamerę wynosi co najmniej 95% tempa zmierzonego przy 1 kamerze. Ogranicznik aplikacji daje przy 1 kamerze ok. 9 kl./s (nie 10), więc to on jest punktem odniesienia.
- **RAM procesu** — pamięć całego procesu testu (wszystkie kamery, modele YOLO i SFace, bufory klatek), czyli tyle, ile zajmowałby serwer aplikacji. **Pamięć karty** dotyczy całej karty, łącznie z innymi programami.
