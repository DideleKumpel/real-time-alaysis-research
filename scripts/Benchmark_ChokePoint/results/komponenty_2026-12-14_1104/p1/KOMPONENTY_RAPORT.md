# Statystyki komponentów — Portal 1 — wnętrze, sztuczne oświetlenie

Ramka wzorcowa: szer. 2.94×, wys. 4.26× rozstawu oczu, środek -0.35× poniżej oczu (kalibracja na desktop/yolo26m, n = 292). Próbek testowych: 900, osób w galerii-kandydatach: 25, przebiegi: 3 (różne losowania domowników). Rejestracja zawsze w dzień.

## 1. Sam model twarzy (wycinek wzorcowy z ground truth — bez wpływu YOLO)

**dzień**

| face_model | rank-1 | AUC weryf. | EER | TAR@FAR1% | TAR@FAR0,1% | DIR@FAR1% | accuracy (próg app) | bal. acc. (próg app) | FAR (próg app) | najl. bal. acc. | najl. próg | d′ | ms/twarz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFace | 95.0 ± 1.5% | 0.961 ± 0.003 | 11.2 ± 0.7% | 68.9 ± 2.5% | 53.3 ± 9.8% | 57.0 ± 3.6% | 82.8 ± 1.2% | 80.6 ± 1.6% | 8.6 ± 1.5% | 81.0 ± 1.5% | 0.320 ± 0.005 | 2.587 ± 0.070 | 18 |
| VGG-Face | 91.8 ± 0.7% | 0.984 ± 0.004 | 6.4 ± 0.2% | 80.4 ± 2.0% | 70.0 ± 1.9% | 71.9 ± 3.0% | 45.6 ± 2.4% | 53.3 ± 2.1% | 85.2 ± 3.5% | 86.8 ± 1.0% | 0.455 ± 0.028 | 3.347 ± 0.067 | 47 |
| Facenet512 | 85.8 ± 2.4% | 0.962 ± 0.002 | 9.7 ± 1.0% | 67.0 ± 1.1% | 49.0 ± 5.7% | 50.9 ± 3.5% | 80.6 ± 0.7% | 79.5 ± 1.0% | 15.4 ± 0.8% | 80.5 ± 0.9% | 0.275 ± 0.009 | 2.787 ± 0.060 | 84 |
| GhostFaceNet | 77.6 ± 2.3% | 0.894 ± 0.003 | 19.3 ± 1.6% | 50.6 ± 1.5% | 33.6 ± 3.4% | 31.9 ± 7.7% | 33.3 ± 0.9% | 40.6 ± 1.0% | 95.7 ± 0.3% | 70.9 ± 1.2% | 0.388 ± 0.028 | 1.837 ± 0.024 | 83 |
| ArcFace | 70.6 ± 6.3% | 0.625 ± 0.015 | 44.3 ± 1.9% | 4.2 ± 0.3% | 0.9 ± 0.8% | 0.0 ± 0.0% | 28.3 ± 2.5% | 35.3 ± 3.2% | 100.0 ± 0.0% | 50.0 ± 0.0% | 0.000 | 0.491 ± 0.059 | 52 |
| Facenet | 63.4 ± 0.3% | 0.732 ± 0.002 | 34.2 ± 0.7% | 3.2 ± 1.3% | 1.3 ± 0.2% | 1.0 ± 0.3% | 27.1 ± 0.4% | 33.2 ± 0.3% | 96.9 ± 0.7% | 50.2 ± 0.1% | 0.023 ± 0.003 | 1.002 ± 0.013 | 83 |

**noc (symulacja)**

| face_model | rank-1 | AUC weryf. | EER | TAR@FAR1% | TAR@FAR0,1% | DIR@FAR1% | accuracy (próg app) | bal. acc. (próg app) | FAR (próg app) | najl. bal. acc. | najl. próg | d′ | ms/twarz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFace | 46.9 ± 5.6% | 0.739 ± 0.016 | 33.5 ± 0.4% | 18.2 ± 3.5% | 6.8 ± 1.3% | 6.4 ± 1.0% | 60.9 ± 0.2% | 51.1 ± 0.2% | 0.0 ± 0.0% | 54.6 ± 1.3% | 0.477 ± 0.028 | 0.938 ± 0.077 | 19 |
| VGG-Face | 38.4 ± 1.3% | 0.682 ± 0.037 | 37.8 ± 3.7% | 18.4 ± 3.1% | 9.1 ± 2.9% | 9.4 ± 3.6% | 32.7 ± 9.4% | 32.8 ± 7.8% | 67.4 ± 15.9% | 55.3 ± 1.9% | 0.547 ± 0.033 | 0.744 ± 0.114 | 47 |
| GhostFaceNet | 24.0 ± 2.2% | 0.626 ± 0.019 | 40.5 ± 1.3% | 5.6 ± 2.1% | 2.1 ± 0.4% | 1.8 ± 0.4% | 15.4 ± 9.6% | 16.5 ± 8.0% | 89.2 ± 16.2% | 50.6 ± 0.1% | 0.367 ± 0.047 | 0.475 ± 0.081 | 82 |
| Facenet512 | 13.3 ± 1.3% | 0.551 ± 0.004 | 46.8 ± 0.5% | 3.4 ± 2.0% | 1.4 ± 0.5% | 1.4 ± 0.5% | 40.5 ± 19.7% | 34.6 ± 15.5% | 36.1 ± 36.3% | 50.4 ± 0.1% | 0.183 ± 0.070 | 0.186 ± 0.023 | 89 |
| ArcFace | 12.6 ± 1.6% | 0.532 ± 0.008 | 46.6 ± 1.8% | 1.2 ± 0.4% | 0.1 ± 0.2% | 0.0 ± 0.0% | 5.0 ± 0.7% | 6.3 ± 0.8% | 100.0 ± 0.0% | 50.0 ± 0.0% | 0.000 | 0.041 ± 0.037 | 54 |
| Facenet | 10.6 ± 1.8% | 0.501 ± 0.027 | 49.5 ± 2.2% | 1.8 ± 0.7% | 0.5 ± 0.2% | 0.3 ± 0.0% | 6.5 ± 1.5% | 7.0 ± 1.4% | 95.6 ± 2.1% | 50.1 ± 0.1% | 0.027 ± 0.023 | 0.075 ± 0.018 | 90 |

![modele twarzy](charts/K1_modele_twarzy.png)

## 2. Samo YOLO (bez modelu twarzy)

**dzień**

| yolo | precyzja głowy | recall głowy | F1 głowy | recall osoby | czytelne (≥ min px) | fałsz. głowy/kl. | fałsz. na pustej kl. | IoU z ramką wzorc. | przesunięcie oczu | ms/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo26s-night | 97.8% | 99.8% | 98.8% | 99.4% | 98.0% | 0.022 | 0.000 | 0.686 | 0.159 | 12 |
| yolo26s | 93.7% | 99.8% | 96.7% | 99.9% | 98.6% | 0.067 | 0.211 | 0.688 | 0.156 | 11 |
| yolov8m | 75.6% | 100.0% | 86.1% | 100.0% | 98.6% | 0.323 | 0.400 | 0.693 | 0.169 | 11 |
| yolov8n | 74.6% | 100.0% | 85.5% | 100.0% | 98.4% | 0.340 | 0.656 | 0.689 | 0.160 | 8.926 |
| yolov8m-night | 74.2% | 100.0% | 85.2% | 100.0% | 97.8% | 0.348 | 0.333 | 0.687 | 0.168 | 11 |
| yolov8n-night | 74.1% | 100.0% | 85.1% | 99.4% | 98.0% | 0.350 | 0.667 | 0.691 | 0.162 | 8.507 |
| yolo26m-night | 73.7% | 99.6% | 84.7% | 99.8% | 95.9% | 0.356 | 0.333 | 0.685 | 0.174 | 13 |
| yolo26m | 72.9% | 99.9% | 84.3% | 99.7% | 97.0% | 0.371 | 0.333 | 0.685 | 0.181 | 13 |

**noc (symulacja)**

| yolo | precyzja głowy | recall głowy | F1 głowy | recall osoby | czytelne (≥ min px) | fałsz. głowy/kl. | fałsz. na pustej kl. | IoU z ramką wzorc. | przesunięcie oczu | ms/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov8m-night | 97.6% | 95.0% | 96.3% | 95.7% | 94.7% | 0.023 | 0.022 | 0.684 | 0.166 | 33 |
| yolo26s-night | 97.9% | 94.4% | 96.2% | 94.6% | 94.4% | 0.020 | 0.033 | 0.685 | 0.154 | 26 |
| yolov8n-night | 95.7% | 93.3% | 94.5% | 90.1% | 92.8% | 0.042 | 0.089 | 0.682 | 0.159 | 13 |
| yolo26m-night | 89.0% | 95.3% | 92.1% | 95.7% | 94.7% | 0.118 | 0.122 | 0.680 | 0.168 | 14 |
| yolov8m | 99.5% | 62.9% | 77.1% | 55.3% | 62.9% | 0.003 | 0.000 | 0.657 | 0.146 | 12 |
| yolo26m | 98.5% | 50.2% | 66.5% | 48.0% | 50.0% | 0.008 | 0.000 | 0.632 | 0.161 | 14 |
| yolo26s | 99.3% | 49.1% | 65.7% | 38.9% | 49.1% | 0.003 | 0.000 | 0.659 | 0.134 | 26 |
| yolov8n | 100.0% | 44.3% | 61.4% | 49.9% | 44.3% | 0.000 | 0.000 | 0.668 | 0.157 | 12 |

**Efekt fine-tuningu nocnego — samo YOLO** (model bazowy → wersja `-night`, te same klatki):

| Warunki | Model bazowy → nocny | Recall głowy | Głowa czytelna | Fałszywe głowy / kl. |
|---|---|---|---|---|
| dzień | yolo26m → yolo26m-night | 99.9 → 99.6% (-0.3 pp) | 97.0 → 95.9% (-1.1 pp) | 0.371 → 0.356 (-0.016) |
| dzień | yolo26s → yolo26s-night | 99.8 → 99.8% (+0.0 pp) | 98.6 → 98.0% (-0.6 pp) | 0.067 → 0.022 (-0.044) |
| dzień | yolov8m → yolov8m-night | 100.0 → 100.0% (+0.0 pp) | 98.6 → 97.8% (-0.8 pp) | 0.323 → 0.348 (+0.024) |
| dzień | yolov8n → yolov8n-night | 100.0 → 100.0% (+0.0 pp) | 98.4 → 98.0% (-0.4 pp) | 0.340 → 0.350 (+0.010) |
| noc (symulacja) | yolo26m → yolo26m-night | 50.2 → 95.3% (+45.1 pp) | 50.0 → 94.7% (+44.7 pp) | 0.008 → 0.118 (+0.110) |
| noc (symulacja) | yolo26s → yolo26s-night | 49.1 → 94.4% (+45.3 pp) | 49.1 → 94.4% (+45.3 pp) | 0.003 → 0.020 (+0.017) |
| noc (symulacja) | yolov8m → yolov8m-night | 62.9 → 95.0% (+32.1 pp) | 62.9 → 94.7% (+31.8 pp) | 0.003 → 0.023 (+0.020) |
| noc (symulacja) | yolov8n → yolov8n-night | 44.3 → 93.3% (+49.0 pp) | 44.3 → 92.8% (+48.4 pp) | 0.000 → 0.042 (+0.042) |

![YOLO](charts/K2_yolo.png)

## 3. Wpływ wycięcia YOLO na rozpoznawanie (stały model: SFace)

Ten sam model twarzy, różne wycinki. Wiersz „wzorcowy (GT)” to górna granica z poziomu 1; Δ = strata przez wycięcie danego YOLO. „Wszystkie” liczy próbki bez wykrytej głowy jako błąd.

**dzień**

| crop | rank-1 (czytelne) | rank-1 (wszystkie) | czytelne | AUC weryf. | TAR@FAR1% | accuracy (próg app) | Δ rank-1 | Δ AUC |
|---|---|---|---|---|---|---|---|---|
| wzorcowy (GT) | 95.0 ± 1.5% | – | 100.0 ± 0.0% | 0.961 ± 0.003 | 68.9 ± 2.5% | 82.8 ± 1.2% | +0.0 pp | +0.000 |
| yolo26m-night | 88.9 ± 1.8% | 85.6 ± 1.0% | 95.9 ± 0.0% | 0.933 ± 0.000 | 62.6 ± 2.3% | 78.4 ± 0.9% | -6.1 pp | -0.028 |
| yolo26m | 88.6 ± 1.7% | 86.3 ± 1.3% | 97.0 ± 0.0% | 0.920 ± 0.007 | 58.3 ± 3.5% | 77.3 ± 0.8% | -6.4 pp | -0.041 |
| yolov8n | 88.1 ± 2.0% | 86.7 ± 1.5% | 98.4 ± 0.0% | 0.928 ± 0.013 | 57.3 ± 4.7% | 76.1 ± 1.3% | -6.9 pp | -0.032 |
| yolov8n-night | 87.8 ± 1.4% | 85.8 ± 0.7% | 98.0 ± 0.0% | 0.929 ± 0.013 | 57.1 ± 3.3% | 76.8 ± 1.3% | -7.2 pp | -0.032 |
| yolov8m-night | 87.8 ± 1.4% | 85.7 ± 1.2% | 97.8 ± 0.0% | 0.914 ± 0.010 | 55.5 ± 2.9% | 76.0 ± 0.7% | -7.2 pp | -0.047 |
| yolo26s-night | 87.0 ± 1.0% | 85.2 ± 0.8% | 98.0 ± 0.0% | 0.923 ± 0.011 | 57.6 ± 3.9% | 74.9 ± 2.1% | -8.0 pp | -0.037 |
| yolov8m | 86.9 ± 0.7% | 85.6 ± 0.9% | 98.6 ± 0.0% | 0.917 ± 0.015 | 56.6 ± 3.3% | 75.9 ± 1.5% | -8.1 pp | -0.044 |
| yolo26s | 86.5 ± 1.5% | 85.2 ± 1.4% | 98.6 ± 0.0% | 0.924 ± 0.015 | 57.4 ± 4.7% | 76.3 ± 1.6% | -8.5 pp | -0.037 |

**noc (symulacja)**

| crop | rank-1 (czytelne) | rank-1 (wszystkie) | czytelne | AUC weryf. | TAR@FAR1% | accuracy (próg app) | Δ rank-1 | Δ AUC |
|---|---|---|---|---|---|---|---|---|
| wzorcowy (GT) | 46.9 ± 5.6% | – | 100.0 ± 0.0% | 0.739 ± 0.016 | 18.2 ± 3.5% | 60.9 ± 0.2% | +0.0 pp | +0.000 |
| yolov8n-night | 41.0 ± 8.8% | 38.1 ± 8.1% | 92.8 ± 0.0% | 0.721 ± 0.038 | 10.7 ± 3.8% | 60.2 ± 0.3% | -6.0 pp | -0.018 |
| yolov8n | 40.7 ± 4.4% | 18.1 ± 2.4% | 44.3 ± 0.0% | 0.691 ± 0.036 | 10.0 ± 3.6% | 60.0 ± 4.7% | -6.3 pp | -0.048 |
| yolo26s | 38.7 ± 3.3% | 19.0 ± 0.8% | 49.1 ± 0.0% | 0.684 ± 0.021 | 7.4 ± 3.3% | 60.0 ± 3.8% | -8.2 pp | -0.055 |
| yolo26s-night | 38.6 ± 6.5% | 36.2 ± 6.1% | 94.4 ± 0.0% | 0.703 ± 0.035 | 9.4 ± 1.4% | 60.6 ± 0.5% | -8.3 pp | -0.036 |
| yolov8m-night | 38.5 ± 7.7% | 36.4 ± 7.2% | 94.7 ± 0.0% | 0.704 ± 0.028 | 10.5 ± 1.5% | 60.3 ± 0.5% | -8.4 pp | -0.035 |
| yolo26m-night | 37.4 ± 9.2% | 35.5 ± 8.5% | 94.7 ± 0.0% | 0.702 ± 0.026 | 8.9 ± 1.1% | 60.4 ± 0.9% | -9.5 pp | -0.037 |
| yolo26m | 36.1 ± 2.5% | 18.1 ± 0.5% | 50.0 ± 0.0% | 0.671 ± 0.031 | 10.6 ± 2.4% | 60.3 ± 4.1% | -10.9 pp | -0.068 |
| yolov8m | 35.0 ± 3.9% | 22.1 ± 1.7% | 62.9 ± 0.0% | 0.651 ± 0.024 | 7.5 ± 1.2% | 60.0 ± 1.5% | -12.0 pp | -0.088 |

![wycięcie](charts/K3_wplyw_wyciecia.png)

## Objaśnienia

- **rank-1**: odsetek próbek domowników, dla których najbliższa osoba w galerii to ta właściwa (identyfikacja w zbiorze zamkniętym, bez progu).
- **AUC / EER weryf.**: weryfikacja 1:1 (próbka vs zdjęcia jednego domownika: ta sama osoba czy nie). AUC 1,0 = idealne rozdzielenie.
- **TAR@FAR1% / 0,1%**: odsetek poprawnie przyjętych par tej samej osoby przy progu, który przepuszcza 1% / 0,1% par różnych osób.
- **DIR@FAR1%**: zbiór otwarty jak w aplikacji: domownik rozpoznany poprawnie, przy progu, przy którym 1% obcych zostaje przyjętych.
- **accuracy / bal. acc. (próg app)**: decyzja dokładnie jak FaceMatcher z progiem aplikacji: domownik → właściwe imię, obcy → odrzucony. Zbalansowana = średnia z obu grup (obcych jest zwykle więcej).
- **najl. bal. acc. / najl. próg**: najlepszy wynik przy dowolnym progu; duża różnica względem progu aplikacji oznacza, że próg jest źle dobrany do tego modelu.
- **d′**: rozdzielenie rozkładów odległości tej samej i różnych osób (im więcej, tym lepiej).
- **precyzja głowy**: ramki „head”, w których są oczy osoby z ground truth / wszystkie ramki „head” (osoby bez oznaczonych oczu obniżają ją lekko).
- **IoU z ramką wzorc.**, **przesunięcie oczu**: na ile ramka YOLO jest powtarzalna względem oczu (przesunięcie środka ramki od oczu / szerokość ramki).
