# Benchmark pipeline'u Guardian na zbiorze ChokePoint — Portal 1 — wnętrze, sztuczne oświetlenie

- Data: 2026-12-16T05:55:50
- Przebiegi: 3 (ziarna: [2027, 2028, 2029])
- Sekwencje: P1E_S1_C1, P1E_S1_C2, P1E_S1_C3, P1E_S2_C1, P1E_S2_C2, P1E_S2_C3, P1E_S3_C1, P1E_S3_C2, P1E_S3_C3, P1E_S4_C1, P1E_S4_C2, P1E_S4_C3
- Czułość: poziom 3 · krok klatek: 3 (= 10 kl./s analizy) · augmentacja: True
- Sprzęt: Windows-10-10.0.26300-SP0 · AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD · torch 2.14.1+cu130, CUDA: NVIDIA GeForce RTX 5070 Ti · tensorflow 2.21.0, GPU dla TF: 0

## Dzień

**Najlepsza kombinacja:** `yolo26m-night` + `SFace` — F1 alarmów 92.0 ± 0.7 %, fałszywe alarmy u domowników 14.1 ± 2.6 %, wykryci obcy 93.1 ± 0.9 %, 29.4 FPS.

| # | YOLO | Model twarzy | F1 alarmów [%] | Obcy wykryci [%] | Fałszywe alarmy [%] | TAR klatek [%] | FAR klatek [%] | EER [%] | AUC | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yolo26m-night | SFace | 92.0 ± 0.7 | 93.1 ± 0.9 | 14.1 ± 2.6 | 68.1 ± 2.2 | 12.4 ± 1.6 | 23.8 ± 1.0 | 0.816 ± 0.006 | 29.4 ± 0.2 |
| 2 | yolo26s | SFace | 90.8 ± 1.8 | 90.9 ± 1.1 | 14.1 ± 5.7 | 68.2 ± 5.2 | 14.3 ± 1.4 | 24.8 ± 2.5 | 0.799 ± 0.027 | 26.7 ± 6.5 |
| 3 | yolo26m | SFace | 90.8 ± 2.4 | 91.9 ± 1.5 | 15.9 ± 6.8 | 65.5 ± 4.8 | 12.5 ± 1.8 | 25.7 ± 3.0 | 0.792 ± 0.025 | 24.8 ± 5.8 |
| 4 | yolov8n | SFace | 90.4 ± 1.6 | 91.6 ± 1.1 | 16.7 ± 5.6 | 66.3 ± 6.1 | 14.4 ± 0.4 | 26.2 ± 4.0 | 0.785 ± 0.040 | 33.8 ± 0.8 |
| 5 | yolov8n-night | SFace | 89.8 ± 1.0 | 90.1 ± 2.3 | 15.9 ± 5.7 | 67.9 ± 6.0 | 14.4 ± 1.7 | 25.2 ± 3.6 | 0.792 ± 0.037 | 32.7 ± 2.5 |
| 6 | yolov8m | SFace | 89.7 ± 3.5 | 91.9 ± 2.7 | 19.6 ± 7.2 | 64.5 ± 5.1 | 13.4 ± 1.9 | 27.1 ± 3.5 | 0.778 ± 0.031 | 26.0 ± 7.6 |
| 7 | yolov8m-night | SFace | 89.2 ± 0.6 | 93.1 ± 1.9 | 23.3 ± 5.6 | 62.7 ± 4.1 | 12.4 ± 1.9 | 27.8 ± 2.5 | 0.769 ± 0.021 | 31.6 ± 0.2 |
| 8 | yolo26s-night | SFace | 89.2 ± 2.7 | 89.6 ± 3.4 | 17.0 ± 6.5 | 66.0 ± 5.5 | 16.1 ± 1.1 | 26.8 ± 3.7 | 0.785 ± 0.039 | 33.1 ± 2.8 |

## Noc (symulacja)

**Najlepsza kombinacja:** `yolov8n-night` + `SFace` — F1 alarmów 75.0 ± 0.0 %, fałszywe alarmy u domowników 100.0 ± 0.0 %, wykryci obcy 100.0 ± 0.0 %, 32.7 FPS.

| # | YOLO | Model twarzy | F1 alarmów [%] | Obcy wykryci [%] | Fałszywe alarmy [%] | TAR klatek [%] | FAR klatek [%] | EER [%] | AUC | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yolov8n-night | SFace | 75.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 1.0 ± 0.2 | 0.5 ± 0.8 | 67.3 ± 2.2 | 0.257 ± 0.036 | 32.7 ± 2.6 |
| 2 | yolov8m-night | SFace | 75.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 1.3 ± 0.5 | 0.2 ± 0.1 | 69.7 ± 4.5 | 0.244 ± 0.053 | 30.5 ± 0.7 |
| 3 | yolo26m-night | SFace | 75.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 1.2 ± 0.4 | 0.3 ± 0.2 | 69.3 ± 2.0 | 0.243 ± 0.032 | 29.4 ± 0.3 |
| 4 | yolo26s-night | SFace | 75.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 1.5 ± 0.2 | 0.4 ± 0.4 | 69.7 ± 2.4 | 0.243 ± 0.031 | 26.1 ± 1.9 |
| 5 | yolov8m | SFace | 68.5 ± 2.5 | 82.7 ± 2.6 | 88.1 ± 6.1 | 0.4 ± 0.3 | 0.2 ± 0.1 | 73.1 ± 1.7 | 0.200 ± 0.024 | 29.8 ± 9.9 |
| 6 | yolov8n | SFace | 66.0 ± 4.2 | 74.6 ± 5.6 | 77.0 ± 4.6 | 0.4 ± 0.3 | 0.2 ± 0.2 | 70.2 ± 2.1 | 0.227 ± 0.032 | 46.3 ± 3.1 |
| 7 | yolo26m | SFace | 65.5 ± 3.2 | 74.3 ± 4.1 | 78.9 ± 4.0 | 0.3 ± 0.0 | 0.0 ± 0.0 | 70.8 ± 4.7 | 0.217 ± 0.043 | 30.2 ± 11.4 |
| 8 | yolo26s | SFace | 64.8 ± 2.3 | 72.8 ± 3.1 | 77.8 ± 2.9 | 0.3 ± 0.1 | 0.3 ± 0.3 | 69.5 ± 0.9 | 0.235 ± 0.018 | 35.1 ± 6.4 |

## Detekcja (YOLO)

| Warunki | YOLO | Recall głowy [%] | Recall osoby [%] | Głowa czytelna ≥60 px [%] | Fałszywe głowy / kl. | Fałszywe detekcje na pustej kl. | ms / kl. |
|---|---|---|---|---|---|---|---|
| dzień | yolov8m-night | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.7 ± 0.0 | 0.353 ± 0.000 | 0.333 ± 0.000 | 12.2 ± 0.1 |
| dzień | yolov8n | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.8 ± 0.0 | 0.342 ± 0.000 | 0.652 ± 0.006 | 10.1 ± 0.7 |
| dzień | yolov8n-night | 100.0 ± 0.0 | 99.9 ± 0.0 | 99.8 ± 0.0 | 0.354 ± 0.001 | 0.652 ± 0.006 | 10.4 ± 1.2 |
| dzień | yolov8m | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.8 ± 0.0 | 0.321 ± 0.002 | 0.407 ± 0.050 | 20.9 ± 13.8 |
| dzień | yolo26m | 99.9 ± 0.0 | 99.9 ± 0.0 | 99.6 ± 0.1 | 0.354 ± 0.000 | 0.333 ± 0.000 | 20.9 ± 9.4 |
| dzień | yolo26m-night | 99.9 ± 0.0 | 99.8 ± 0.0 | 99.4 ± 0.1 | 0.354 ± 0.000 | 0.333 ± 0.000 | 14.6 ± 0.1 |
| dzień | yolo26s-night | 99.8 ± 0.0 | 99.8 ± 0.1 | 99.6 ± 0.0 | 0.012 ± 0.000 | 0.000 ± 0.000 | 11.2 ± 2.1 |
| dzień | yolo26s | 99.8 ± 0.1 | 99.9 ± 0.0 | 99.6 ± 0.1 | 0.045 ± 0.002 | 0.270 ± 0.006 | 19.0 ± 10.5 |
| noc (symulacja) | yolov8m-night | 98.4 ± 0.2 | 98.9 ± 0.1 | 98.4 ± 0.2 | 0.019 ± 0.001 | 0.041 ± 0.017 | 13.2 ± 0.6 |
| noc (symulacja) | yolo26m-night | 98.3 ± 0.2 | 98.9 ± 0.2 | 98.3 ± 0.2 | 0.094 ± 0.006 | 0.178 ± 0.019 | 14.5 ± 0.2 |
| noc (symulacja) | yolo26s-night | 98.0 ± 0.0 | 98.3 ± 0.0 | 98.0 ± 0.0 | 0.012 ± 0.001 | 0.044 ± 0.019 | 18.7 ± 3.9 |
| noc (symulacja) | yolov8n-night | 97.3 ± 0.2 | 97.6 ± 0.2 | 97.3 ± 0.2 | 0.032 ± 0.000 | 0.063 ± 0.023 | 11.2 ± 1.9 |
| noc (symulacja) | yolov8m | 77.7 ± 0.1 | 71.5 ± 0.2 | 77.7 ± 0.1 | 0.003 ± 0.001 | 0.000 ± 0.000 | 21.0 ± 14.5 |
| noc (symulacja) | yolo26s | 65.8 ± 0.4 | 55.9 ± 0.4 | 65.8 ± 0.4 | 0.001 ± 0.001 | 0.000 ± 0.000 | 16.3 ± 5.8 |
| noc (symulacja) | yolo26m | 65.0 ± 0.5 | 65.5 ± 0.1 | 64.9 ± 0.5 | 0.001 ± 0.000 | 0.000 ± 0.000 | 24.2 ± 17.4 |
| noc (symulacja) | yolov8n | 59.7 ± 0.6 | 68.0 ± 0.4 | 59.7 ± 0.6 | 0.001 ± 0.000 | 0.000 ± 0.000 | 9.9 ± 1.4 |

**Efekt fine-tuningu nocnego — samo YOLO** (model bazowy → wersja `-night`, te same klatki):

| Warunki | Model bazowy → nocny | Recall głowy | Głowa czytelna | Fałszywe głowy / kl. |
|---|---|---|---|---|
| dzień | yolo26m → yolo26m-night | 99.9 → 99.9% (-0.0 pp) | 99.6 → 99.4% (-0.1 pp) | 0.354 → 0.354 (-0.000) |
| dzień | yolo26s → yolo26s-night | 99.8 → 99.8% (+0.0 pp) | 99.6 → 99.6% (-0.0 pp) | 0.045 → 0.012 (-0.033) |
| dzień | yolov8m → yolov8m-night | 100.0 → 100.0% (+0.0 pp) | 99.8 → 99.7% (-0.1 pp) | 0.321 → 0.353 (+0.032) |
| dzień | yolov8n → yolov8n-night | 100.0 → 100.0% (+0.0 pp) | 99.8 → 99.8% (-0.0 pp) | 0.342 → 0.354 (+0.011) |
| noc (symulacja) | yolo26m → yolo26m-night | 65.0 → 98.3% (+33.4 pp) | 64.9 → 98.3% (+33.3 pp) | 0.001 → 0.094 (+0.092) |
| noc (symulacja) | yolo26s → yolo26s-night | 65.8 → 98.0% (+32.2 pp) | 65.8 → 98.0% (+32.2 pp) | 0.001 → 0.012 (+0.010) |
| noc (symulacja) | yolov8m → yolov8m-night | 77.7 → 98.4% (+20.8 pp) | 77.7 → 98.4% (+20.7 pp) | 0.003 → 0.019 (+0.016) |
| noc (symulacja) | yolov8n → yolov8n-night | 59.7 → 97.3% (+37.7 pp) | 59.7 → 97.3% (+37.6 pp) | 0.001 → 0.032 (+0.031) |

**Efekt fine-tuningu nocnego — cały pipeline** (model bazowy → wersja `-night`, te same klatki):

| Warunki | Model bazowy → nocny | Model twarzy | F1 alarmów | TAR klatek |
|---|---|---|---|---|
| dzień | yolo26m → yolo26m-night | SFace | 90.8 → 92.0% (+1.2 pp) | 65.5 → 68.1% (+2.6 pp) |
| dzień | yolo26s → yolo26s-night | SFace | 90.8 → 89.2% (-1.6 pp) | 68.2 → 66.0% (-2.2 pp) |
| dzień | yolov8m → yolov8m-night | SFace | 89.7 → 89.2% (-0.4 pp) | 64.5 → 62.7% (-1.7 pp) |
| dzień | yolov8n → yolov8n-night | SFace | 90.4 → 89.8% (-0.6 pp) | 66.3 → 67.9% (+1.6 pp) |
| noc (symulacja) | yolo26m → yolo26m-night | SFace | 65.5 → 75.0% (+9.5 pp) | 0.3 → 1.2% (+0.9 pp) |
| noc (symulacja) | yolo26s → yolo26s-night | SFace | 64.8 → 75.0% (+10.2 pp) | 0.3 → 1.5% (+1.2 pp) |
| noc (symulacja) | yolov8m → yolov8m-night | SFace | 68.5 → 75.0% (+6.5 pp) | 0.4 → 1.3% (+0.9 pp) |
| noc (symulacja) | yolov8n → yolov8n-night | SFace | 66.0 → 75.0% (+9.0 pp) | 0.4 → 1.0% (+0.6 pp) |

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
