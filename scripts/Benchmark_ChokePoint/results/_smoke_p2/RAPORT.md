# Benchmark pipeline'u Guardian na zbiorze ChokePoint

- Data: 2026-11-15T05:13:22
- Przebiegi: 1 (ziarna: [2027])
- Sekwencje: P1E_S1_C1, P1E_S1_C2, P1E_S1_C3, P1E_S2_C1, P1E_S2_C2, P1E_S2_C3, P1E_S3_C1, P1E_S3_C2, P1E_S3_C3, P1E_S4_C1, P1E_S4_C2, P1E_S4_C3, P2E_S1_C1.1, P2E_S1_C1.2, P2E_S1_C2.1, P2E_S1_C2.2, P2E_S1_C3.1, P2E_S1_C3.2, P2E_S2_C1.1, P2E_S2_C1.2, P2E_S2_C2.1, P2E_S2_C2.2, P2E_S2_C3.1, P2E_S2_C3.2, P2E_S3_C1.1, P2E_S3_C1.2, P2E_S3_C2.1, P2E_S3_C2.2, P2E_S3_C3.1, P2E_S3_C3.2, P2E_S4_C1.1, P2E_S4_C1.2, P2E_S4_C2.1, P2E_S4_C2.2, P2E_S4_C3.1, P2E_S4_C3.2
- Czułość: poziom 3 · krok klatek: 15 (= 2 kl./s analizy) · augmentacja: True
- Sprzęt: Windows-10-10.0.26200-SP0 · AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD · torch 2.14.1+cu130, CUDA: NVIDIA GeForce RTX 5070 Ti · tensorflow 2.21.0, GPU dla TF: 0

## Dzień

**Najlepsza kombinacja:** `yolov8n` + `Facenet512` — F1 alarmów 63.2 ± 0.0 %, fałszywe alarmy u domowników 0.0 ± 0.0 %, wykryci obcy 46.2 ± 0.0 %, 15.1 FPS.

| # | YOLO | Model twarzy | F1 alarmów [%] | Obcy wykryci [%] | Fałszywe alarmy [%] | TAR klatek [%] | FAR klatek [%] | EER [%] | AUC | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yolov8n | Facenet512 | 63.2 ± 0.0 | 46.2 ± 0.0 | 0.0 ± 0.0 | 46.2 ± 0.0 | 34.9 ± 0.0 | 35.3 ± 0.0 | 0.655 ± 0.000 | 15.1 ± 0.0 |
| 2 | yolov8n | Facenet | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 35.9 ± 0.0 | 98.4 ± 0.0 | 67.3 ± 0.0 | 0.260 ± 0.000 | 15.2 ± 0.0 |

## Noc (symulacja)

**Najlepsza kombinacja:** `yolov8n` + `Facenet512` — F1 alarmów 62.2 ± 0.0 %, fałszywe alarmy u domowników 50.0 ± 0.0 %, wykryci obcy 53.8 ± 0.0 %, 72.7 FPS.

| # | YOLO | Model twarzy | F1 alarmów [%] | Obcy wykryci [%] | Fałszywe alarmy [%] | TAR klatek [%] | FAR klatek [%] | EER [%] | AUC | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yolov8n | Facenet512 | 62.2 ± 0.0 | 53.8 ± 0.0 | 50.0 ± 0.0 | 0.0 ± 0.0 | 88.9 ± 0.0 | 100.0 ± 0.0 | 0.000 ± 0.000 | 72.7 ± 0.0 |
| 2 | yolov8n | Facenet | 59.1 ± 0.0 | 50.0 ± 0.0 | 50.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.000 ± 0.000 | 73.9 ± 0.0 |

## Detekcja (YOLO)

| Warunki | YOLO | Recall głowy [%] | Recall osoby [%] | Głowa czytelna ≥60 px [%] | Fałszywe głowy / kl. | Fałszywe detekcje na pustej kl. | ms / kl. |
|---|---|---|---|---|---|---|---|
| dzień | yolov8n | 65.5 ± 0.0 | 2.2 ± 0.0 | 65.5 ± 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 5.8 ± 0.0 |
| noc (symulacja) | yolov8n | 8.6 ± 0.0 | 78.4 ± 0.0 | 8.6 ± 0.0 | 0.000 ± 0.000 | 0.050 ± 0.000 | 6.2 ± 0.0 |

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
