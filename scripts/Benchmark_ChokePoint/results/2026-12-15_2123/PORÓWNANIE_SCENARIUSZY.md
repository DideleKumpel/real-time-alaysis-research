# Porównanie scenariuszy

| Scenariusz | Warunki | Najlepsza kombinacja | F1 alarmów [%] | TAR klatek [%] | FAR klatek [%] | Recall głowy [%] | Domyślny YOLO | F1 domyślnego YOLO [%] |
|---|---|---|---|---|---|---|---|---|
| Portal 1 — wnętrze, sztuczne oświetlenie | dzień | yolo26m-night + SFace | 92.0 ± 0.7 | 68.1 ± 2.2 | 12.4 ± 1.6 | 99.9 ± 0.0 | yolo26m-night | 92.0 ± 0.7 |
| Portal 1 — wnętrze, sztuczne oświetlenie | noc (symulacja) | yolov8n-night + SFace | 75.0 ± 0.0 | 1.0 ± 0.2 | 0.5 ± 0.8 | 97.3 ± 0.2 | yolo26m-night | 75.0 ± 0.0 |
| Portal 2 — wnętrze ze światłem z zewnątrz (zmienne oświetlenie) | dzień | yolo26s-night + SFace | 88.1 ± 1.5 | 48.8 ± 2.7 | 4.2 ± 0.5 | 99.7 ± 0.1 | yolo26m-night | 86.9 ± 2.4 |
| Portal 2 — wnętrze ze światłem z zewnątrz (zmienne oświetlenie) | noc (symulacja) | yolov8n-night + SFace | 79.2 ± 0.2 | 0.4 ± 0.1 | 0.1 ± 0.1 | 99.9 ± 0.0 | yolo26m-night | 79.2 ± 0.2 |

![porównanie](porownanie_scenariuszy.png)

Szczegóły każdego scenariusza: `<scenariusz>/RAPORT.md`.