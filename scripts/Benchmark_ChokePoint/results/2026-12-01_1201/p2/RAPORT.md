# Benchmark pipeline'u Guardian na zbiorze ChokePoint — Portal 2 — wnętrze ze światłem z zewnątrz (zmienne oświetlenie)

- Data: 2026-12-01T19:25:43
- Przebiegi: 3 (ziarna: [2027, 2028, 2029])
- Sekwencje: P2E_S1_C1.1, P2E_S1_C1.2, P2E_S1_C2.1, P2E_S1_C2.2, P2E_S1_C3.1, P2E_S1_C3.2, P2E_S2_C1.1, P2E_S2_C1.2, P2E_S2_C2.1, P2E_S2_C2.2, P2E_S2_C3.1, P2E_S2_C3.2, P2E_S3_C1.1, P2E_S3_C1.2, P2E_S3_C2.1, P2E_S3_C2.2, P2E_S3_C3.1, P2E_S3_C3.2, P2E_S4_C1.1, P2E_S4_C1.2, P2E_S4_C2.1, P2E_S4_C2.2, P2E_S4_C3.1, P2E_S4_C3.2
- Czułość: poziom 3 · krok klatek: 3 (= 10 kl./s analizy) · augmentacja: True
- Sprzęt: Windows-10-10.0.26200-SP0 · AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD · torch 2.14.1+cu130, CUDA: NVIDIA GeForce RTX 5070 Ti · tensorflow 2.21.0, GPU dla TF: 0

## Dzień

**Najlepsza kombinacja:** `yolo26s` + `SFace` — F1 alarmów 88.6 ± 1.5 %, fałszywe alarmy u domowników 32.0 ± 2.4 %, wykryci obcy 93.0 ± 2.0 %, 50.3 FPS.

| # | YOLO | Model twarzy | F1 alarmów [%] | Obcy wykryci [%] | Fałszywe alarmy [%] | TAR klatek [%] | FAR klatek [%] | EER [%] | AUC | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yolo26s | SFace | 88.6 ± 1.5 | 93.0 ± 2.0 | 32.0 ± 2.4 | 30.3 ± 2.2 | 3.4 ± 0.6 | 22.4 ± 2.7 | 0.824 ± 0.033 | 50.3 ± 6.4 |
| 2 | yolov8m-night | SFace | 87.1 ± 2.3 | 95.9 ± 1.0 | 46.1 ± 8.6 | 36.5 ± 3.3 | 4.0 ± 0.2 | 25.9 ± 3.0 | 0.784 ± 0.039 | 39.0 ± 2.5 |
| 3 | yolo26s-night | SFace | 86.8 ± 1.1 | 93.5 ± 0.6 | 42.0 ± 6.7 | 28.2 ± 1.5 | 3.2 ± 1.0 | 26.4 ± 2.6 | 0.770 ± 0.027 | 48.8 ± 6.4 |
| 4 | yolov8m | SFace | 86.4 ± 0.7 | 96.7 ± 1.2 | 51.3 ± 1.4 | 33.3 ± 2.8 | 3.8 ± 0.3 | 27.2 ± 2.8 | 0.769 ± 0.038 | 39.5 ± 2.2 |
| 5 | yolo26m | SFace | 86.2 ± 1.0 | 97.1 ± 1.8 | 53.5 ± 1.4 | 38.1 ± 2.4 | 4.1 ± 0.2 | 26.9 ± 3.7 | 0.769 ± 0.051 | 33.3 ± 2.6 |
| 6 | yolov8n | SFace | 85.7 ± 1.0 | 87.1 ± 2.0 | 30.9 ± 4.6 | 31.2 ± 2.5 | 2.6 ± 0.6 | 20.8 ± 0.5 | 0.839 ± 0.009 | 53.6 ± 5.6 |
| 7 | yolo26m-night | SFace | 85.6 ± 1.5 | 94.1 ± 1.6 | 49.1 ± 3.7 | 35.8 ± 1.8 | 5.4 ± 1.2 | 28.8 ± 4.9 | 0.749 ± 0.071 | 37.1 ± 3.1 |
| 8 | yolov8n-night | SFace | 84.0 ± 1.0 | 89.6 ± 2.4 | 45.4 ± 1.2 | 33.8 ± 2.2 | 3.2 ± 0.9 | 24.2 ± 1.6 | 0.805 ± 0.012 | 46.2 ± 4.1 |

## Noc (symulacja)

**Najlepsza kombinacja:** `yolo26m` + `SFace` — F1 alarmów 78.8 ± 0.1 %, fałszywe alarmy u domowników 97.4 ± 0.6 %, wykryci obcy 98.4 ± 0.3 %, 48.1 FPS.

| # | YOLO | Model twarzy | F1 alarmów [%] | Obcy wykryci [%] | Fałszywe alarmy [%] | TAR klatek [%] | FAR klatek [%] | EER [%] | AUC | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yolo26m | SFace | 78.8 ± 0.1 | 98.4 ± 0.3 | 97.4 ± 0.6 | 0.1 ± 0.1 | 0.2 ± 0.1 | 85.5 ± 4.1 | 0.094 ± 0.027 | 48.1 ± 5.3 |
| 2 | yolo26m-night | SFace | 78.7 ± 0.3 | 98.4 ± 0.3 | 98.1 ± 1.3 | 0.2 ± 0.1 | 0.2 ± 0.0 | 80.0 ± 0.6 | 0.137 ± 0.006 | 39.1 ± 3.1 |
| 3 | yolov8m-night | SFace | 78.0 ± 1.1 | 96.3 ± 1.5 | 96.3 ± 1.7 | 0.2 ± 0.1 | 0.1 ± 0.1 | 78.7 ± 0.7 | 0.150 ± 0.008 | 40.8 ± 0.3 |
| 4 | yolov8n | SFace | 77.9 ± 0.5 | 94.7 ± 1.2 | 92.2 ± 1.9 | 0.0 ± 0.0 | 0.0 ± 0.0 | 84.9 ± 3.0 | 0.104 ± 0.037 | 69.8 ± 3.9 |
| 5 | yolo26s-night | SFace | 75.1 ± 1.5 | 88.3 ± 2.0 | 88.8 ± 3.3 | 0.2 ± 0.1 | 0.0 ± 0.0 | 76.5 ± 4.4 | 0.177 ± 0.040 | 35.3 ± 4.0 |
| 6 | yolo26s | SFace | 73.8 ± 1.0 | 84.3 ± 1.6 | 84.0 ± 1.6 | 0.1 ± 0.1 | 0.0 ± 0.0 | 72.8 ± 5.1 | 0.233 ± 0.049 | 50.2 ± 5.1 |
| 7 | yolov8n-night | SFace | 70.6 ± 2.0 | 76.5 ± 2.8 | 76.2 ± 2.4 | 0.2 ± 0.0 | 0.3 ± 0.1 | 76.9 ± 1.5 | 0.174 ± 0.025 | 53.7 ± 4.1 |
| 8 | yolov8m | SFace | 67.7 ± 1.9 | 69.7 ± 1.3 | 68.8 ± 6.7 | 0.0 ± 0.0 | 0.0 ± 0.0 | 83.3 ± 3.7 | 0.113 ± 0.044 | 72.9 ± 5.6 |

## Detekcja (YOLO)

| Warunki | YOLO | Recall głowy [%] | Recall osoby [%] | Głowa czytelna ≥60 px [%] | Fałszywe głowy / kl. | Fałszywe detekcje na pustej kl. | ms / kl. |
|---|---|---|---|---|---|---|---|
| dzień | yolo26m | 86.7 ± 0.2 | 20.6 ± 0.2 | 86.5 ± 0.2 | 0.064 ± 0.000 | 0.000 ± 0.000 | 12.8 ± 1.9 |
| dzień | yolo26m-night | 80.0 ± 0.1 | 9.3 ± 0.1 | 79.8 ± 0.1 | 0.040 ± 0.000 | 0.000 ± 0.000 | 11.6 ± 2.1 |
| dzień | yolov8m-night | 78.7 ± 0.2 | 4.7 ± 0.1 | 78.5 ± 0.2 | 0.039 ± 0.001 | 0.000 ± 0.000 | 10.4 ± 1.3 |
| dzień | yolov8m | 76.3 ± 0.1 | 8.9 ± 0.2 | 76.2 ± 0.1 | 0.044 ± 0.001 | 0.000 ± 0.000 | 10.4 ± 1.2 |
| dzień | yolov8n-night | 72.0 ± 0.1 | 3.6 ± 0.2 | 71.9 ± 0.1 | 0.002 ± 0.000 | 0.000 ± 0.000 | 8.2 ± 1.8 |
| dzień | yolov8n | 60.7 ± 0.2 | 3.8 ± 0.1 | 60.6 ± 0.2 | 0.000 ± 0.000 | 0.000 ± 0.000 | 7.5 ± 1.9 |
| dzień | yolo26s-night | 57.7 ± 0.2 | 33.5 ± 0.1 | 57.7 ± 0.2 | 0.034 ± 0.001 | 0.000 ± 0.000 | 9.4 ± 2.7 |
| dzień | yolo26s | 56.6 ± 0.2 | 28.8 ± 0.3 | 56.6 ± 0.3 | 0.016 ± 0.001 | 0.000 ± 0.000 | 9.3 ± 2.6 |
| noc (symulacja) | yolo26m-night | 67.3 ± 0.4 | 26.4 ± 0.4 | 67.1 ± 0.3 | 0.003 ± 0.001 | 0.007 ± 0.003 | 13.0 ± 1.8 |
| noc (symulacja) | yolov8m-night | 56.1 ± 0.4 | 14.2 ± 0.3 | 55.9 ± 0.5 | 0.010 ± 0.003 | 0.069 ± 0.016 | 13.8 ± 0.4 |
| noc (symulacja) | yolov8n-night | 38.4 ± 0.1 | 12.2 ± 0.3 | 38.4 ± 0.1 | 0.000 ± 0.000 | 0.000 ± 0.000 | 11.3 ± 1.1 |
| noc (symulacja) | yolo26m | 35.5 ± 1.0 | 89.0 ± 0.3 | 35.5 ± 0.9 | 0.004 ± 0.001 | 0.081 ± 0.020 | 14.1 ± 2.3 |
| noc (symulacja) | yolo26s-night | 34.8 ± 0.5 | 40.1 ± 0.5 | 34.8 ± 0.5 | 0.020 ± 0.001 | 0.033 ± 0.010 | 21.6 ± 3.3 |
| noc (symulacja) | yolov8n | 14.6 ± 0.2 | 79.6 ± 0.3 | 14.6 ± 0.2 | 0.001 ± 0.001 | 0.020 ± 0.020 | 11.5 ± 0.8 |
| noc (symulacja) | yolov8m | 6.3 ± 0.2 | 44.6 ± 0.4 | 6.3 ± 0.2 | 0.000 ± 0.000 | 0.000 ± 0.000 | 12.6 ± 0.9 |
| noc (symulacja) | yolo26s | 4.2 ± 0.1 | 67.5 ± 0.1 | 4.2 ± 0.1 | 0.000 ± 0.000 | 0.002 ± 0.003 | 19.2 ± 2.1 |

**Efekt fine-tuningu nocnego — samo YOLO** (model bazowy → wersja `-night`, te same klatki):

| Warunki | Model bazowy → nocny | Recall głowy | Głowa czytelna | Fałszywe głowy / kl. |
|---|---|---|---|---|
| dzień | yolo26m → yolo26m-night | 86.7 → 80.0% (-6.7 pp) | 86.5 → 79.8% (-6.7 pp) | 0.064 → 0.040 (-0.024) |
| dzień | yolo26s → yolo26s-night | 56.6 → 57.7% (+1.1 pp) | 56.6 → 57.7% (+1.1 pp) | 0.016 → 0.034 (+0.018) |
| dzień | yolov8m → yolov8m-night | 76.3 → 78.7% (+2.4 pp) | 76.2 → 78.5% (+2.3 pp) | 0.044 → 0.039 (-0.005) |
| dzień | yolov8n → yolov8n-night | 60.7 → 72.0% (+11.2 pp) | 60.6 → 71.9% (+11.3 pp) | 0.000 → 0.002 (+0.002) |
| noc (symulacja) | yolo26m → yolo26m-night | 35.5 → 67.3% (+31.7 pp) | 35.5 → 67.1% (+31.6 pp) | 0.004 → 0.003 (-0.001) |
| noc (symulacja) | yolo26s → yolo26s-night | 4.2 → 34.8% (+30.6 pp) | 4.2 → 34.8% (+30.6 pp) | 0.000 → 0.020 (+0.020) |
| noc (symulacja) | yolov8m → yolov8m-night | 6.3 → 56.1% (+49.9 pp) | 6.3 → 55.9% (+49.6 pp) | 0.000 → 0.010 (+0.009) |
| noc (symulacja) | yolov8n → yolov8n-night | 14.6 → 38.4% (+23.9 pp) | 14.6 → 38.4% (+23.9 pp) | 0.001 → 0.000 (-0.001) |

**Efekt fine-tuningu nocnego — cały pipeline** (model bazowy → wersja `-night`, te same klatki):

| Warunki | Model bazowy → nocny | Model twarzy | F1 alarmów | TAR klatek |
|---|---|---|---|---|
| dzień | yolo26m → yolo26m-night | SFace | 86.2 → 85.6% (-0.6 pp) | 38.1 → 35.8% (-2.3 pp) |
| dzień | yolo26s → yolo26s-night | SFace | 88.6 → 86.8% (-1.8 pp) | 30.3 → 28.2% (-2.1 pp) |
| dzień | yolov8m → yolov8m-night | SFace | 86.4 → 87.1% (+0.7 pp) | 33.3 → 36.5% (+3.3 pp) |
| dzień | yolov8n → yolov8n-night | SFace | 85.7 → 84.0% (-1.7 pp) | 31.2 → 33.8% (+2.6 pp) |
| noc (symulacja) | yolo26m → yolo26m-night | SFace | 78.8 → 78.7% (-0.1 pp) | 0.1 → 0.2% (+0.1 pp) |
| noc (symulacja) | yolo26s → yolo26s-night | SFace | 73.8 → 75.1% (+1.3 pp) | 0.1 → 0.2% (+0.1 pp) |
| noc (symulacja) | yolov8m → yolov8m-night | SFace | 67.7 → 78.0% (+10.3 pp) | 0.0 → 0.2% (+0.2 pp) |
| noc (symulacja) | yolov8n → yolov8n-night | SFace | 77.9 → 70.6% (-7.2 pp) | 0.0 → 0.2% (+0.2 pp) |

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
