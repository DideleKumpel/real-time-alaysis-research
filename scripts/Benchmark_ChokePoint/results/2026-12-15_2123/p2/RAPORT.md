# Benchmark pipeline'u Guardian na zbiorze ChokePoint — Portal 2 — wnętrze ze światłem z zewnątrz (zmienne oświetlenie)

- Data: 2026-12-16T05:55:53
- Przebiegi: 3 (ziarna: [2027, 2028, 2029])
- Sekwencje: P2E_S1_C1.1, P2E_S1_C1.2, P2E_S1_C2.1, P2E_S1_C2.2, P2E_S1_C3.1, P2E_S1_C3.2, P2E_S2_C1.1, P2E_S2_C1.2, P2E_S2_C2.1, P2E_S2_C2.2, P2E_S2_C3.1, P2E_S2_C3.2, P2E_S3_C1.1, P2E_S3_C1.2, P2E_S3_C2.1, P2E_S3_C2.2, P2E_S3_C3.1, P2E_S3_C3.2, P2E_S4_C1.1, P2E_S4_C1.2, P2E_S4_C2.1, P2E_S4_C2.2, P2E_S4_C3.1, P2E_S4_C3.2
- Czułość: poziom 3 · krok klatek: 3 (= 10 kl./s analizy) · augmentacja: True
- Sprzęt: Windows-10-10.0.26300-SP0 · AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD · torch 2.14.1+cu130, CUDA: NVIDIA GeForce RTX 5070 Ti · tensorflow 2.21.0, GPU dla TF: 0

## Dzień

**Najlepsza kombinacja:** `yolo26s-night` + `SFace` — F1 alarmów 88.1 ± 1.5 %, fałszywe alarmy u domowników 51.0 ± 7.1 %, wykryci obcy 99.8 ± 0.3 %, 34.0 FPS.

| # | YOLO | Model twarzy | F1 alarmów [%] | Obcy wykryci [%] | Fałszywe alarmy [%] | TAR klatek [%] | FAR klatek [%] | EER [%] | AUC | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yolo26s-night | SFace | 88.1 ± 1.5 | 99.8 ± 0.3 | 51.0 ± 7.1 | 48.8 ± 2.7 | 4.2 ± 0.5 | 28.2 ± 4.1 | 0.750 ± 0.062 | 34.0 ± 0.3 |
| 2 | yolo26s | SFace | 87.2 ± 2.0 | 99.4 ± 0.6 | 54.3 ± 9.8 | 46.8 ± 4.5 | 2.7 ± 1.5 | 26.0 ± 3.3 | 0.783 ± 0.039 | 34.0 ± 0.2 |
| 3 | yolo26m-night | SFace | 86.9 ± 2.4 | 99.6 ± 0.3 | 56.5 ± 11.5 | 43.2 ± 4.4 | 1.9 ± 0.5 | 24.3 ± 4.0 | 0.803 ± 0.049 | 32.0 ± 0.1 |
| 4 | yolov8m-night | SFace | 86.8 ± 1.5 | 100.0 ± 0.0 | 58.0 ± 7.8 | 42.1 ± 4.7 | 1.9 ± 0.7 | 27.9 ± 2.7 | 0.763 ± 0.035 | 32.5 ± 0.0 |
| 5 | yolov8m | SFace | 85.7 ± 2.4 | 99.8 ± 0.3 | 63.2 ± 12.2 | 39.1 ± 5.1 | 2.0 ± 0.5 | 29.0 ± 2.6 | 0.750 ± 0.044 | 31.9 ± 0.6 |
| 6 | yolo26m | SFace | 85.7 ± 2.6 | 100.0 ± 0.0 | 64.0 ± 13.8 | 39.6 ± 5.2 | 1.9 ± 0.8 | 27.8 ± 1.1 | 0.762 ± 0.022 | 31.6 ± 0.3 |
| 7 | yolov8n-night | SFace | 85.5 ± 1.8 | 99.4 ± 0.6 | 63.2 ± 8.2 | 41.5 ± 4.1 | 3.0 ± 0.7 | 28.5 ± 2.2 | 0.758 ± 0.034 | 34.0 ± 0.2 |
| 8 | yolov8n | SFace | 85.2 ± 2.4 | 99.0 ± 1.2 | 63.6 ± 9.9 | 40.0 ± 4.1 | 2.9 ± 0.8 | 29.0 ± 1.6 | 0.751 ± 0.023 | 33.7 ± 0.3 |

## Noc (symulacja)

**Najlepsza kombinacja:** `yolov8n-night` + `SFace` — F1 alarmów 79.2 ± 0.2 %, fałszywe alarmy u domowników 100.0 ± 0.0 %, wykryci obcy 100.0 ± 0.0 %, 34.8 FPS.

| # | YOLO | Model twarzy | F1 alarmów [%] | Obcy wykryci [%] | Fałszywe alarmy [%] | TAR klatek [%] | FAR klatek [%] | EER [%] | AUC | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yolov8n-night | SFace | 79.2 ± 0.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.4 ± 0.1 | 0.1 ± 0.1 | 77.9 ± 2.4 | 0.155 ± 0.022 | 34.8 ± 0.2 |
| 2 | yolo26m-night | SFace | 79.2 ± 0.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.3 ± 0.1 | 0.0 ± 0.0 | 77.4 ± 1.3 | 0.155 ± 0.011 | 32.2 ± 0.4 |
| 3 | yolov8m-night | SFace | 79.2 ± 0.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.1 ± 0.1 | 0.1 ± 0.1 | 77.4 ± 1.5 | 0.159 ± 0.019 | 26.0 ± 0.4 |
| 4 | yolo26s-night | SFace | 79.2 ± 0.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.2 ± 0.2 | 0.1 ± 0.1 | 77.2 ± 1.6 | 0.164 ± 0.016 | 22.9 ± 0.3 |
| 5 | yolo26m | SFace | 79.2 ± 0.2 | 99.6 ± 0.3 | 98.9 ± 1.1 | 0.0 ± 0.0 | 0.0 ± 0.0 | 80.0 ± 2.6 | 0.127 ± 0.023 | 35.1 ± 1.2 |
| 6 | yolov8m | SFace | 79.1 ± 0.2 | 99.4 ± 0.6 | 98.9 ± 0.0 | 0.1 ± 0.1 | 0.0 ± 0.0 | 79.6 ± 1.2 | 0.136 ± 0.009 | 26.9 ± 1.3 |
| 7 | yolo26s | SFace | 78.9 ± 0.2 | 99.2 ± 0.3 | 99.3 ± 0.6 | 0.1 ± 0.0 | 0.0 ± 0.0 | 78.7 ± 3.0 | 0.149 ± 0.024 | 24.1 ± 0.4 |
| 8 | yolov8n | SFace | 78.8 ± 0.2 | 98.8 ± 0.6 | 98.5 ± 1.3 | 0.0 ± 0.0 | 0.0 ± 0.0 | 81.6 ± 0.6 | 0.121 ± 0.013 | 42.4 ± 0.8 |

## Detekcja (YOLO)

| Warunki | YOLO | Recall głowy [%] | Recall osoby [%] | Głowa czytelna ≥60 px [%] | Fałszywe głowy / kl. | Fałszywe detekcje na pustej kl. | ms / kl. |
|---|---|---|---|---|---|---|---|
| dzień | yolov8m-night | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.8 ± 0.0 | 0.132 ± 0.001 | 0.000 ± 0.000 | 10.4 ± 0.0 |
| dzień | yolov8n | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.0 | 0.120 ± 0.001 | 0.000 ± 0.000 | 8.8 ± 0.2 |
| dzień | yolov8n-night | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.0 | 0.121 ± 0.000 | 0.000 ± 0.000 | 8.6 ± 0.2 |
| dzień | yolov8m | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.8 ± 0.0 | 0.129 ± 0.000 | 0.000 ± 0.000 | 10.6 ± 0.2 |
| dzień | yolo26m | 99.8 ± 0.1 | 99.9 ± 0.0 | 99.6 ± 0.1 | 0.129 ± 0.001 | 0.000 ± 0.000 | 11.2 ± 0.2 |
| dzień | yolo26s-night | 99.7 ± 0.1 | 99.8 ± 0.0 | 99.6 ± 0.1 | 0.129 ± 0.001 | 0.000 ± 0.000 | 8.7 ± 0.2 |
| dzień | yolo26m-night | 99.6 ± 0.1 | 99.9 ± 0.1 | 99.4 ± 0.1 | 0.132 ± 0.001 | 0.000 ± 0.000 | 11.1 ± 0.1 |
| dzień | yolo26s | 99.5 ± 0.1 | 99.7 ± 0.0 | 99.3 ± 0.1 | 0.132 ± 0.001 | 0.000 ± 0.000 | 8.8 ± 0.2 |
| noc (symulacja) | yolov8m-night | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.8 ± 0.0 | 0.078 ± 0.001 | 0.002 ± 0.003 | 18.4 ± 0.6 |
| noc (symulacja) | yolov8n-night | 99.9 ± 0.0 | 99.9 ± 0.0 | 99.7 ± 0.0 | 0.066 ± 0.002 | 0.000 ± 0.000 | 9.0 ± 0.2 |
| noc (symulacja) | yolo26m-night | 99.5 ± 0.1 | 99.8 ± 0.0 | 99.3 ± 0.1 | 0.081 ± 0.001 | 0.013 ± 0.006 | 11.3 ± 0.4 |
| noc (symulacja) | yolo26s-night | 99.5 ± 0.0 | 99.6 ± 0.0 | 99.4 ± 0.0 | 0.076 ± 0.001 | 0.007 ± 0.008 | 23.8 ± 0.6 |
| noc (symulacja) | yolov8m | 91.0 ± 0.2 | 94.3 ± 0.3 | 90.9 ± 0.1 | 0.019 ± 0.002 | 0.000 ± 0.000 | 19.5 ± 1.4 |
| noc (symulacja) | yolo26s | 90.6 ± 0.1 | 92.7 ± 0.0 | 90.5 ± 0.1 | 0.037 ± 0.000 | 0.000 ± 0.000 | 23.5 ± 0.8 |
| noc (symulacja) | yolo26m | 88.4 ± 0.2 | 93.9 ± 0.5 | 88.2 ± 0.2 | 0.014 ± 0.001 | 0.000 ± 0.000 | 11.6 ± 0.8 |
| noc (symulacja) | yolov8n | 76.3 ± 0.3 | 92.0 ± 0.2 | 76.3 ± 0.3 | 0.010 ± 0.001 | 0.000 ± 0.000 | 9.1 ± 0.4 |

**Efekt fine-tuningu nocnego — samo YOLO** (model bazowy → wersja `-night`, te same klatki):

| Warunki | Model bazowy → nocny | Recall głowy | Głowa czytelna | Fałszywe głowy / kl. |
|---|---|---|---|---|
| dzień | yolo26m → yolo26m-night | 99.8 → 99.6% (-0.2 pp) | 99.6 → 99.4% (-0.2 pp) | 0.129 → 0.132 (+0.003) |
| dzień | yolo26s → yolo26s-night | 99.5 → 99.7% (+0.2 pp) | 99.3 → 99.6% (+0.3 pp) | 0.132 → 0.129 (-0.003) |
| dzień | yolov8m → yolov8m-night | 100.0 → 100.0% (+0.0 pp) | 99.8 → 99.8% (+0.0 pp) | 0.129 → 0.132 (+0.003) |
| dzień | yolov8n → yolov8n-night | 100.0 → 100.0% (+0.0 pp) | 99.9 → 99.9% (-0.0 pp) | 0.120 → 0.121 (+0.001) |
| noc (symulacja) | yolo26m → yolo26m-night | 88.4 → 99.5% (+11.1 pp) | 88.2 → 99.3% (+11.1 pp) | 0.014 → 0.081 (+0.067) |
| noc (symulacja) | yolo26s → yolo26s-night | 90.6 → 99.5% (+8.9 pp) | 90.5 → 99.4% (+8.8 pp) | 0.037 → 0.076 (+0.039) |
| noc (symulacja) | yolov8m → yolov8m-night | 91.0 → 100.0% (+8.9 pp) | 90.9 → 99.8% (+8.8 pp) | 0.019 → 0.078 (+0.059) |
| noc (symulacja) | yolov8n → yolov8n-night | 76.3 → 99.9% (+23.5 pp) | 76.3 → 99.7% (+23.5 pp) | 0.010 → 0.066 (+0.057) |

**Efekt fine-tuningu nocnego — cały pipeline** (model bazowy → wersja `-night`, te same klatki):

| Warunki | Model bazowy → nocny | Model twarzy | F1 alarmów | TAR klatek |
|---|---|---|---|---|
| dzień | yolo26m → yolo26m-night | SFace | 85.7 → 86.9% (+1.3 pp) | 39.6 → 43.2% (+3.5 pp) |
| dzień | yolo26s → yolo26s-night | SFace | 87.2 → 88.1% (+0.9 pp) | 46.8 → 48.8% (+1.9 pp) |
| dzień | yolov8m → yolov8m-night | SFace | 85.7 → 86.8% (+1.1 pp) | 39.1 → 42.1% (+3.0 pp) |
| dzień | yolov8n → yolov8n-night | SFace | 85.2 → 85.5% (+0.3 pp) | 40.0 → 41.5% (+1.5 pp) |
| noc (symulacja) | yolo26m → yolo26m-night | SFace | 79.2 → 79.2% (+0.0 pp) | 0.0 → 0.3% (+0.2 pp) |
| noc (symulacja) | yolo26s → yolo26s-night | SFace | 78.9 → 79.2% (+0.3 pp) | 0.1 → 0.2% (+0.1 pp) |
| noc (symulacja) | yolov8m → yolov8m-night | SFace | 79.1 → 79.2% (+0.1 pp) | 0.1 → 0.1% (+0.0 pp) |
| noc (symulacja) | yolov8n → yolov8n-night | SFace | 78.8 → 79.2% (+0.3 pp) | 0.0 → 0.4% (+0.4 pp) |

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
