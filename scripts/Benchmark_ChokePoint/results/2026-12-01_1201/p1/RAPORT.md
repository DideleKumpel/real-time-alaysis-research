# Benchmark pipeline'u Guardian na zbiorze ChokePoint — Portal 1 — wnętrze, sztuczne oświetlenie

- Data: 2026-12-01T19:25:40
- Przebiegi: 3 (ziarna: [2027, 2028, 2029])
- Sekwencje: P1E_S1_C1, P1E_S1_C2, P1E_S1_C3, P1E_S2_C1, P1E_S2_C2, P1E_S2_C3, P1E_S3_C1, P1E_S3_C2, P1E_S3_C3, P1E_S4_C1, P1E_S4_C2, P1E_S4_C3
- Czułość: poziom 3 · krok klatek: 3 (= 10 kl./s analizy) · augmentacja: True
- Sprzęt: Windows-10-10.0.26200-SP0 · AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD · torch 2.14.1+cu130, CUDA: NVIDIA GeForce RTX 5070 Ti · tensorflow 2.21.0, GPU dla TF: 0

## Dzień

**Najlepsza kombinacja:** `yolo26m` + `SFace` — F1 alarmów 91.1 ± 0.5 %, fałszywe alarmy u domowników 11.5 ± 5.5 %, wykryci obcy 90.1 ± 2.3 %, 34.1 FPS.

| # | YOLO | Model twarzy | F1 alarmów [%] | Obcy wykryci [%] | Fałszywe alarmy [%] | TAR klatek [%] | FAR klatek [%] | EER [%] | AUC | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yolo26m | SFace | 91.1 ± 0.5 | 90.1 ± 2.3 | 11.5 ± 5.5 | 69.8 ± 3.7 | 16.0 ± 0.9 | 24.9 ± 2.3 | 0.804 ± 0.021 | 34.1 ± 0.1 |
| 2 | yolov8m | SFace | 89.4 ± 2.8 | 88.1 ± 3.2 | 13.7 ± 5.5 | 67.3 ± 3.5 | 16.6 ± 1.6 | 26.0 ± 2.6 | 0.780 ± 0.023 | 35.5 ± 0.0 |
| 3 | yolo26s | SFace | 89.0 ± 1.8 | 84.9 ± 1.1 | 8.9 ± 5.1 | 68.8 ± 3.4 | 20.1 ± 0.9 | 23.1 ± 3.3 | 0.820 ± 0.025 | 39.6 ± 0.3 |
| 4 | yolov8n-night | SFace | 88.8 ± 1.7 | 86.4 ± 3.7 | 12.2 ± 4.4 | 63.9 ± 2.4 | 15.6 ± 2.0 | 23.4 ± 2.6 | 0.816 ± 0.023 | 39.6 ± 3.5 |
| 5 | yolo26m-night | SFace | 88.7 ± 2.6 | 84.9 ± 2.4 | 10.0 ± 4.0 | 68.3 ± 2.9 | 19.6 ± 1.0 | 24.5 ± 3.2 | 0.806 ± 0.028 | 30.0 ± 1.1 |
| 6 | yolo26s-night | SFace | 88.6 ± 0.6 | 85.2 ± 3.2 | 10.7 ± 4.2 | 68.1 ± 4.3 | 18.8 ± 0.9 | 26.0 ± 3.6 | 0.795 ± 0.028 | 32.4 ± 0.1 |
| 7 | yolov8m-night | SFace | 88.5 ± 2.7 | 86.2 ± 2.6 | 13.0 ± 4.2 | 67.3 ± 3.7 | 17.4 ± 1.8 | 25.9 ± 2.7 | 0.790 ± 0.032 | 32.3 ± 0.0 |
| 8 | yolov8n | SFace | 88.3 ± 1.1 | 85.9 ± 3.2 | 13.0 ± 6.7 | 61.7 ± 0.9 | 17.0 ± 1.6 | 23.9 ± 2.5 | 0.807 ± 0.022 | 39.4 ± 3.5 |

## Noc (symulacja)

**Najlepsza kombinacja:** `yolo26s-night` + `SFace` — F1 alarmów 74.4 ± 1.5 %, fałszywe alarmy u domowników 96.3 ± 3.6 %, wykryci obcy 97.3 ± 1.7 %, 28.8 FPS.

| # | YOLO | Model twarzy | F1 alarmów [%] | Obcy wykryci [%] | Fałszywe alarmy [%] | TAR klatek [%] | FAR klatek [%] | EER [%] | AUC | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yolo26s-night | SFace | 74.4 ± 1.5 | 97.3 ± 1.7 | 96.3 ± 3.6 | 1.1 ± 0.2 | 0.6 ± 0.4 | 68.3 ± 2.5 | 0.250 ± 0.027 | 28.8 ± 1.4 |
| 2 | yolo26m-night | SFace | 74.3 ± 0.8 | 97.5 ± 2.4 | 97.4 ± 2.8 | 1.3 ± 0.7 | 1.5 ± 1.8 | 70.2 ± 1.3 | 0.230 ± 0.019 | 33.5 ± 0.5 |
| 3 | yolov8m-night | SFace | 74.2 ± 1.1 | 97.8 ± 1.3 | 98.5 ± 2.6 | 1.1 ± 0.8 | 0.4 ± 0.3 | 69.2 ± 1.1 | 0.241 ± 0.018 | 28.0 ± 2.3 |
| 4 | yolov8n-night | SFace | 72.2 ± 4.0 | 90.1 ± 5.5 | 89.3 ± 6.1 | 1.2 ± 0.5 | 1.0 ± 0.8 | 68.6 ± 3.6 | 0.247 ± 0.041 | 41.2 ± 2.6 |
| 5 | yolo26m | SFace | 51.9 ± 7.3 | 48.1 ± 6.6 | 56.3 ± 11.7 | 0.1 ± 0.1 | 0.1 ± 0.2 | 72.6 ± 2.3 | 0.201 ± 0.005 | 62.7 ± 0.9 |
| 6 | yolov8n | SFace | 45.0 ± 6.9 | 37.3 ± 5.5 | 43.0 ± 10.0 | 0.1 ± 0.1 | 0.3 ± 0.3 | 62.2 ± 5.4 | 0.288 ± 0.063 | 70.9 ± 3.3 |
| 7 | yolo26s | SFace | 42.0 ± 10.6 | 32.6 ± 8.0 | 34.4 ± 14.4 | 0.1 ± 0.1 | 3.7 ± 6.4 | 51.4 ± 7.2 | 0.435 ± 0.086 | 54.5 ± 11.9 |
| 8 | yolov8m | SFace | 27.0 ± 6.2 | 18.0 ± 4.1 | 23.3 ± 6.9 | 0.0 ± 0.0 | 0.0 ± 0.0 | 74.7 ± 4.3 | 0.179 ± 0.046 | 60.7 ± 26.5 |

## Detekcja (YOLO)

| Warunki | YOLO | Recall głowy [%] | Recall osoby [%] | Głowa czytelna ≥60 px [%] | Fałszywe głowy / kl. | Fałszywe detekcje na pustej kl. | ms / kl. |
|---|---|---|---|---|---|---|---|
| dzień | yolo26m | 98.8 ± 0.1 | 15.3 ± 0.1 | 98.6 ± 0.1 | 0.157 ± 0.002 | 0.319 ± 0.074 | 11.1 ± 0.1 |
| dzień | yolov8m-night | 98.0 ± 0.1 | 2.0 ± 0.1 | 97.7 ± 0.1 | 0.004 ± 0.000 | 0.041 ± 0.013 | 12.2 ± 0.1 |
| dzień | yolov8m | 97.6 ± 0.1 | 4.9 ± 0.1 | 97.3 ± 0.1 | 0.004 ± 0.000 | 0.000 ± 0.000 | 10.2 ± 0.0 |
| dzień | yolo26s-night | 96.1 ± 0.2 | 1.5 ± 0.1 | 96.0 ± 0.2 | 0.003 ± 0.000 | 0.000 ± 0.000 | 12.7 ± 0.1 |
| dzień | yolo26m-night | 94.3 ± 0.3 | 4.7 ± 0.0 | 94.2 ± 0.3 | 0.002 ± 0.000 | 0.000 ± 0.000 | 15.1 ± 1.1 |
| dzień | yolo26s | 91.5 ± 0.2 | 5.9 ± 0.1 | 91.5 ± 0.2 | 0.006 ± 0.000 | 0.000 ± 0.000 | 8.3 ± 0.2 |
| dzień | yolov8n-night | 88.8 ± 0.2 | 4.8 ± 0.1 | 88.8 ± 0.2 | 0.002 ± 0.000 | 0.026 ± 0.026 | 8.7 ± 2.0 |
| dzień | yolov8n | 84.7 ± 0.1 | 6.3 ± 0.2 | 84.7 ± 0.1 | 0.001 ± 0.000 | 0.000 ± 0.000 | 9.5 ± 1.7 |
| noc (symulacja) | yolov8m-night | 86.9 ± 0.6 | 7.2 ± 0.1 | 86.9 ± 0.6 | 0.011 ± 0.001 | 0.167 ± 0.022 | 18.9 ± 3.2 |
| noc (symulacja) | yolo26s-night | 82.9 ± 0.1 | 4.7 ± 0.2 | 82.9 ± 0.1 | 0.003 ± 0.000 | 0.122 ± 0.058 | 18.9 ± 1.4 |
| noc (symulacja) | yolo26m-night | 79.6 ± 1.1 | 9.5 ± 0.5 | 79.6 ± 1.0 | 0.026 ± 0.002 | 0.204 ± 0.026 | 14.6 ± 0.6 |
| noc (symulacja) | yolov8n-night | 69.7 ± 0.6 | 9.1 ± 0.4 | 69.7 ± 0.6 | 0.000 ± 0.000 | 0.041 ± 0.023 | 11.2 ± 1.4 |
| noc (symulacja) | yolo26m | 24.7 ± 0.2 | 41.8 ± 0.7 | 24.7 ± 0.2 | 0.001 ± 0.000 | 0.026 ± 0.006 | 11.3 ± 0.2 |
| noc (symulacja) | yolov8m | 14.2 ± 0.2 | 7.2 ± 0.5 | 14.2 ± 0.2 | 0.001 ± 0.000 | 0.007 ± 0.013 | 17.0 ± 11.2 |
| noc (symulacja) | yolov8n | 10.6 ± 0.3 | 38.5 ± 0.3 | 10.6 ± 0.3 | 0.000 ± 0.000 | 0.022 ± 0.011 | 12.0 ± 0.7 |
| noc (symulacja) | yolo26s | 2.2 ± 0.1 | 33.4 ± 0.2 | 2.2 ± 0.1 | 0.000 ± 0.000 | 0.000 ± 0.000 | 18.4 ± 4.2 |

**Efekt fine-tuningu nocnego — samo YOLO** (model bazowy → wersja `-night`, te same klatki):

| Warunki | Model bazowy → nocny | Recall głowy | Głowa czytelna | Fałszywe głowy / kl. |
|---|---|---|---|---|
| dzień | yolo26m → yolo26m-night | 98.8 → 94.3% (-4.5 pp) | 98.6 → 94.2% (-4.4 pp) | 0.157 → 0.002 (-0.155) |
| dzień | yolo26s → yolo26s-night | 91.5 → 96.1% (+4.6 pp) | 91.5 → 96.0% (+4.5 pp) | 0.006 → 0.003 (-0.002) |
| dzień | yolov8m → yolov8m-night | 97.6 → 98.0% (+0.4 pp) | 97.3 → 97.7% (+0.3 pp) | 0.004 → 0.004 (-0.000) |
| dzień | yolov8n → yolov8n-night | 84.7 → 88.8% (+4.1 pp) | 84.7 → 88.8% (+4.1 pp) | 0.001 → 0.002 (+0.001) |
| noc (symulacja) | yolo26m → yolo26m-night | 24.7 → 79.6% (+54.9 pp) | 24.7 → 79.6% (+54.9 pp) | 0.001 → 0.026 (+0.025) |
| noc (symulacja) | yolo26s → yolo26s-night | 2.2 → 82.9% (+80.7 pp) | 2.2 → 82.9% (+80.7 pp) | 0.000 → 0.003 (+0.003) |
| noc (symulacja) | yolov8m → yolov8m-night | 14.2 → 86.9% (+72.7 pp) | 14.2 → 86.9% (+72.6 pp) | 0.001 → 0.011 (+0.010) |
| noc (symulacja) | yolov8n → yolov8n-night | 10.6 → 69.7% (+59.1 pp) | 10.6 → 69.7% (+59.1 pp) | 0.000 → 0.000 (+0.000) |

**Efekt fine-tuningu nocnego — cały pipeline** (model bazowy → wersja `-night`, te same klatki):

| Warunki | Model bazowy → nocny | Model twarzy | F1 alarmów | TAR klatek |
|---|---|---|---|---|
| dzień | yolo26m → yolo26m-night | SFace | 91.1 → 88.7% (-2.5 pp) | 69.8 → 68.3% (-1.5 pp) |
| dzień | yolo26s → yolo26s-night | SFace | 89.0 → 88.6% (-0.5 pp) | 68.8 → 68.1% (-0.7 pp) |
| dzień | yolov8m → yolov8m-night | SFace | 89.4 → 88.5% (-0.9 pp) | 67.3 → 67.3% (-0.0 pp) |
| dzień | yolov8n → yolov8n-night | SFace | 88.3 → 88.8% (+0.5 pp) | 61.7 → 63.9% (+2.3 pp) |
| noc (symulacja) | yolo26m → yolo26m-night | SFace | 51.9 → 74.3% (+22.4 pp) | 0.1 → 1.3% (+1.2 pp) |
| noc (symulacja) | yolo26s → yolo26s-night | SFace | 42.0 → 74.4% (+32.4 pp) | 0.1 → 1.1% (+1.0 pp) |
| noc (symulacja) | yolov8m → yolov8m-night | SFace | 27.0 → 74.2% (+47.2 pp) | 0.0 → 1.1% (+1.0 pp) |
| noc (symulacja) | yolov8n → yolov8n-night | SFace | 45.0 → 72.2% (+27.2 pp) | 0.1 → 1.2% (+1.1 pp) |

## Wykresy

![01_heatmap_f1_day](charts/01_heatmap_f1_day.png)
![01_heatmap_f1_night](charts/01_heatmap_f1_night.png)
![02_heatmap_tar_day](charts/02_heatmap_tar_day.png)
![02_heatmap_tar_night](charts/02_heatmap_tar_night.png)
![03_heatmap_false_alarms_day](charts/03_heatmap_false_alarms_day.png)
![03_heatmap_false_alarms_night](charts/03_heatmap_false_alarms_night.png)
![04_f1_day_vs_night](charts/04_f1_day_vs_night.png)
![05_head_recall](charts/05_head_recall.png)
![06_readable_rate](charts/06_readable_rate.png)
![07_fps](charts/07_fps.png)
![08_quality_vs_speed](charts/08_quality_vs_speed.png)
![09_night_degradation](charts/09_night_degradation.png)
![10_roc](charts/10_roc.png)
![11_distance_hist](charts/11_distance_hist.png)

## Słownik metryk

- **F1 alarmów** — przejście osoby = zdarzenie; pozytyw = alarm. Obcy z alarmem = TP, domownik z alarmem = FP. Decyzję podejmuje `IncidentEventTracker` z aplikacji przy wybranej czułości.
- **TAR klatek** — odsetek klatek domownika, na których został poprawnie rozpoznany (od końca do końca, łącznie z niewykrytą głową).
- **FAR klatek** — odsetek czytelnych twarzy obcych uznanych za domownika.
- **EER / AUC** — z krzywej ROC zbioru otwartego (DIR vs FAR) przy zmiennym progu; niezależne od progu aplikacji.
- **FPS** — 1000 / (czas YOLO + czas DeepFace dla wszystkich twarzy na klatce).
