# Porównanie scenariuszy

| Scenariusz | Warunki | Najlepsza kombinacja | F1 alarmów [%] | TAR klatek [%] | FAR klatek [%] | Recall głowy [%] | Domyślny YOLO | F1 domyślnego YOLO [%] |
|---|---|---|---|---|---|---|---|---|
| Portal 1 — wnętrze, sztuczne oświetlenie | dzień | yolo26m + SFace | 91.1 ± 0.5 | 69.8 ± 3.7 | 16.0 ± 0.9 | 98.8 ± 0.1 | yolo26m | 91.1 ± 0.5 |
| Portal 1 — wnętrze, sztuczne oświetlenie | noc (symulacja) | yolo26s-night + SFace | 74.4 ± 1.5 | 1.1 ± 0.2 | 0.6 ± 0.4 | 82.9 ± 0.1 | yolo26m-night | 74.3 ± 0.8 |
| Portal 2 — wnętrze ze światłem z zewnątrz (zmienne oświetlenie) | dzień | yolo26s + SFace | 88.6 ± 1.5 | 30.3 ± 2.2 | 3.4 ± 0.6 | 56.6 ± 0.2 | yolo26m | 86.2 ± 1.0 |
| Portal 2 — wnętrze ze światłem z zewnątrz (zmienne oświetlenie) | noc (symulacja) | yolo26m + SFace | 78.8 ± 0.1 | 0.1 ± 0.1 | 0.2 ± 0.1 | 35.5 ± 1.0 | yolo26m-night | 78.7 ± 0.3 |

![porównanie](porownanie_scenariuszy.png)

Szczegóły każdego scenariusza: `<scenariusz>/RAPORT.md`.