# Statystyki komponentów — Portal 1 — wnętrze, sztuczne oświetlenie

Ramka wzorcowa: szer. 2.94×, wys. 4.26× rozstawu oczu, środek -0.35× poniżej oczu (kalibracja na desktop/yolo26m, n = 292). Próbek testowych: 900, osób w galerii-kandydatach: 25, przebiegi: 3 (różne losowania domowników). Rejestracja zawsze w dzień.

## 1. Sam model twarzy (wycinek wzorcowy z ground truth — bez wpływu YOLO)

**dzień**

| face_model | rank-1 | AUC weryf. | EER | TAR@FAR1% | TAR@FAR0,1% | DIR@FAR1% | accuracy (próg app) | bal. acc. (próg app) | FAR (próg app) | najl. bal. acc. | najl. próg | d′ | ms/twarz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFace | 95.0 ± 1.5% | 0.961 ± 0.003 | 11.2 ± 0.7% | 68.9 ± 2.5% | 53.3 ± 9.8% | 57.0 ± 3.6% | 82.8 ± 1.2% | 80.6 ± 1.6% | 8.6 ± 1.5% | 81.0 ± 1.5% | 0.320 ± 0.005 | 2.587 ± 0.070 | 19 |
| VGG-Face | 91.8 ± 0.7% | 0.984 ± 0.004 | 6.4 ± 0.2% | 80.4 ± 2.0% | 70.0 ± 1.9% | 71.9 ± 3.0% | 45.6 ± 2.4% | 53.3 ± 2.1% | 85.2 ± 3.5% | 86.8 ± 1.0% | 0.455 ± 0.028 | 3.347 ± 0.067 | 47 |
| Facenet512 | 85.8 ± 2.4% | 0.962 ± 0.002 | 9.7 ± 1.0% | 67.0 ± 1.1% | 49.0 ± 5.7% | 50.9 ± 3.5% | 80.6 ± 0.7% | 79.5 ± 1.0% | 15.4 ± 0.8% | 80.5 ± 0.9% | 0.275 ± 0.009 | 2.787 ± 0.060 | 85 |
| GhostFaceNet | 77.6 ± 2.3% | 0.894 ± 0.003 | 19.3 ± 1.6% | 50.6 ± 1.5% | 33.6 ± 3.4% | 31.9 ± 7.7% | 33.3 ± 0.9% | 40.6 ± 1.0% | 95.7 ± 0.3% | 70.9 ± 1.2% | 0.388 ± 0.028 | 1.837 ± 0.024 | 81 |
| ArcFace | 70.6 ± 6.3% | 0.625 ± 0.015 | 44.3 ± 1.9% | 4.2 ± 0.3% | 0.9 ± 0.8% | 0.0 ± 0.0% | 28.3 ± 2.5% | 35.3 ± 3.2% | 100.0 ± 0.0% | 50.0 ± 0.0% | 0.000 | 0.491 ± 0.059 | 50 |
| Facenet | 63.4 ± 0.3% | 0.732 ± 0.002 | 34.2 ± 0.7% | 3.2 ± 1.3% | 1.3 ± 0.2% | 1.0 ± 0.3% | 27.1 ± 0.4% | 33.2 ± 0.3% | 96.9 ± 0.7% | 50.2 ± 0.1% | 0.023 ± 0.003 | 1.002 ± 0.013 | 84 |

**noc (symulacja)**

| face_model | rank-1 | AUC weryf. | EER | TAR@FAR1% | TAR@FAR0,1% | DIR@FAR1% | accuracy (próg app) | bal. acc. (próg app) | FAR (próg app) | najl. bal. acc. | najl. próg | d′ | ms/twarz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFace | 46.9 ± 5.6% | 0.739 ± 0.016 | 33.5 ± 0.4% | 18.2 ± 3.5% | 6.8 ± 1.3% | 6.4 ± 1.0% | 60.9 ± 0.2% | 51.1 ± 0.2% | 0.0 ± 0.0% | 54.6 ± 1.3% | 0.477 ± 0.028 | 0.938 ± 0.077 | 19 |
| VGG-Face | 38.4 ± 1.3% | 0.682 ± 0.037 | 37.8 ± 3.7% | 18.4 ± 3.1% | 9.1 ± 2.9% | 9.4 ± 3.6% | 32.7 ± 9.4% | 32.8 ± 7.8% | 67.4 ± 15.9% | 55.3 ± 1.9% | 0.547 ± 0.033 | 0.744 ± 0.114 | 47 |
| GhostFaceNet | 24.0 ± 2.2% | 0.626 ± 0.019 | 40.5 ± 1.3% | 5.6 ± 2.1% | 2.1 ± 0.4% | 1.8 ± 0.4% | 15.4 ± 9.6% | 16.5 ± 8.0% | 89.2 ± 16.2% | 50.6 ± 0.1% | 0.367 ± 0.047 | 0.475 ± 0.081 | 80 |
| Facenet512 | 13.3 ± 1.3% | 0.551 ± 0.004 | 46.8 ± 0.5% | 3.4 ± 2.0% | 1.4 ± 0.5% | 1.4 ± 0.5% | 40.5 ± 19.7% | 34.6 ± 15.5% | 36.1 ± 36.3% | 50.4 ± 0.1% | 0.183 ± 0.070 | 0.186 ± 0.023 | 85 |
| ArcFace | 12.6 ± 1.6% | 0.532 ± 0.008 | 46.6 ± 1.8% | 1.2 ± 0.4% | 0.1 ± 0.2% | 0.0 ± 0.0% | 5.0 ± 0.7% | 6.3 ± 0.8% | 100.0 ± 0.0% | 50.0 ± 0.0% | 0.000 | 0.041 ± 0.037 | 50 |
| Facenet | 10.6 ± 1.8% | 0.501 ± 0.027 | 49.5 ± 2.2% | 1.8 ± 0.7% | 0.5 ± 0.2% | 0.3 ± 0.0% | 6.5 ± 1.5% | 7.0 ± 1.4% | 95.6 ± 2.1% | 50.1 ± 0.1% | 0.027 ± 0.023 | 0.075 ± 0.018 | 85 |

![modele twarzy](charts/K1_modele_twarzy.png)

## 2. Samo YOLO (bez modelu twarzy)

**dzień**

| yolo | precyzja głowy | recall głowy | F1 głowy | recall osoby | czytelne (≥ min px) | fałsz. głowy/kl. | fałsz. na pustej kl. | IoU z ramką wzorc. | przesunięcie oczu | ms/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov8m | 98.6% | 94.8% | 96.7% | 10.0% | 93.6% | 0.013 | 0.000 | 0.681 | 0.191 | 9.833 |
| yolov8m-night | 98.0% | 94.2% | 96.1% | 5.2% | 92.1% | 0.019 | 0.022 | 0.685 | 0.192 | 9.718 |
| yolo26m-night | 98.6% | 87.6% | 92.8% | 8.4% | 87.1% | 0.012 | 0.000 | 0.688 | 0.191 | 11 |
| yolo26s-night | 99.3% | 84.8% | 91.5% | 4.6% | 84.6% | 0.006 | 0.000 | 0.692 | 0.184 | 7.501 |
| yolo26m | 85.5% | 95.8% | 90.4% | 21.8% | 94.2% | 0.162 | 0.200 | 0.684 | 0.194 | 11 |
| yolo26s | 98.3% | 82.8% | 89.9% | 11.2% | 82.8% | 0.014 | 0.000 | 0.698 | 0.182 | 7.646 |
| yolov8n-night | 99.6% | 75.3% | 85.8% | 8.4% | 75.3% | 0.003 | 0.033 | 0.691 | 0.183 | 5.363 |
| yolov8n | 99.7% | 73.4% | 84.6% | 9.2% | 73.4% | 0.002 | 0.000 | 0.686 | 0.182 | 5.623 |

**noc (symulacja)**

| yolo | precyzja głowy | recall głowy | F1 głowy | recall osoby | czytelne (≥ min px) | fałsz. głowy/kl. | fałsz. na pustej kl. | IoU z ramką wzorc. | przesunięcie oczu | ms/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov8m-night | 97.4% | 78.0% | 86.6% | 11.3% | 77.6% | 0.021 | 0.156 | 0.665 | 0.199 | 11 |
| yolo26m-night | 95.4% | 72.0% | 82.1% | 13.2% | 71.7% | 0.034 | 0.200 | 0.673 | 0.200 | 12 |
| yolo26s-night | 98.6% | 70.0% | 81.9% | 5.4% | 70.0% | 0.010 | 0.178 | 0.677 | 0.187 | 13 |
| yolov8n-night | 99.8% | 60.0% | 74.9% | 9.8% | 60.0% | 0.001 | 0.022 | 0.683 | 0.182 | 12 |
| yolo26m | 99.4% | 18.0% | 30.5% | 32.8% | 18.0% | 0.001 | 0.033 | 0.581 | 0.203 | 12 |
| yolov8m | 100.0% | 9.6% | 17.4% | 5.2% | 9.6% | 0.000 | 0.000 | 0.650 | 0.204 | 10 |
| yolov8n | 100.0% | 6.1% | 11.5% | 27.7% | 6.1% | 0.000 | 0.022 | 0.662 | 0.171 | 12 |
| yolo26s | 100.0% | 1.6% | 3.1% | 22.2% | 1.6% | 0.000 | 0.000 | 0.673 | 0.159 | 13 |

**Efekt fine-tuningu nocnego — samo YOLO** (model bazowy → wersja `-night`, te same klatki):

| Warunki | Model bazowy → nocny | Recall głowy | Głowa czytelna | Fałszywe głowy / kl. |
|---|---|---|---|---|
| dzień | yolo26m → yolo26m-night | 95.8 → 87.6% (-8.2 pp) | 94.2 → 87.1% (-7.1 pp) | 0.162 → 0.012 (-0.150) |
| dzień | yolo26s → yolo26s-night | 82.8 → 84.8% (+2.0 pp) | 82.8 → 84.6% (+1.8 pp) | 0.014 → 0.006 (-0.009) |
| dzień | yolov8m → yolov8m-night | 94.8 → 94.2% (-0.6 pp) | 93.6 → 92.1% (-1.4 pp) | 0.013 → 0.019 (+0.006) |
| dzień | yolov8n → yolov8n-night | 73.4 → 75.3% (+1.9 pp) | 73.4 → 75.3% (+1.9 pp) | 0.002 → 0.003 (+0.001) |
| noc (symulacja) | yolo26m → yolo26m-night | 18.0 → 72.0% (+54.0 pp) | 18.0 → 71.7% (+53.7 pp) | 0.001 → 0.034 (+0.033) |
| noc (symulacja) | yolo26s → yolo26s-night | 1.6 → 70.0% (+68.4 pp) | 1.6 → 70.0% (+68.4 pp) | 0.000 → 0.010 (+0.010) |
| noc (symulacja) | yolov8m → yolov8m-night | 9.6 → 78.0% (+68.4 pp) | 9.6 → 77.6% (+68.0 pp) | 0.000 → 0.021 (+0.021) |
| noc (symulacja) | yolov8n → yolov8n-night | 6.1 → 60.0% (+53.9 pp) | 6.1 → 60.0% (+53.9 pp) | 0.000 → 0.001 (+0.001) |

![YOLO](charts/K2_yolo.png)

## 3. Wpływ wycięcia YOLO na rozpoznawanie (stały model: SFace)

Ten sam model twarzy, różne wycinki. Wiersz „wzorcowy (GT)” to górna granica z poziomu 1; Δ = strata przez wycięcie danego YOLO. „Wszystkie” liczy próbki bez wykrytej głowy jako błąd.

**dzień**

| crop | rank-1 (czytelne) | rank-1 (wszystkie) | czytelne | AUC weryf. | TAR@FAR1% | accuracy (próg app) | Δ rank-1 | Δ AUC |
|---|---|---|---|---|---|---|---|---|
| wzorcowy (GT) | 95.0 ± 1.5% | – | 100.0 ± 0.0% | 0.961 ± 0.003 | 68.9 ± 2.5% | 82.8 ± 1.2% | +0.0 pp | +0.000 |
| yolo26s-night | 90.8 ± 0.7% | 77.2 ± 1.0% | 84.6 ± 0.0% | 0.947 ± 0.011 | 64.2 ± 4.4% | 76.4 ± 1.3% | -4.2 pp | -0.013 |
| yolov8n | 90.5 ± 1.4% | 67.3 ± 5.3% | 73.4 ± 0.0% | 0.959 ± 0.009 | 63.9 ± 1.2% | 77.6 ± 1.3% | -4.5 pp | -0.001 |
| yolov8n-night | 90.4 ± 1.3% | 68.2 ± 3.7% | 75.3 ± 0.0% | 0.963 ± 0.005 | 67.7 ± 0.7% | 78.7 ± 0.6% | -4.6 pp | +0.003 |
| yolo26s | 90.1 ± 0.8% | 75.1 ± 1.7% | 82.8 ± 0.0% | 0.953 ± 0.010 | 65.8 ± 2.4% | 77.5 ± 0.9% | -4.9 pp | -0.007 |
| yolo26m | 89.3 ± 0.7% | 84.6 ± 2.3% | 94.2 ± 0.0% | 0.935 ± 0.008 | 62.4 ± 3.6% | 76.9 ± 0.4% | -5.7 pp | -0.026 |
| yolov8m-night | 89.1 ± 2.2% | 81.9 ± 5.1% | 92.1 ± 0.0% | 0.934 ± 0.008 | 60.6 ± 2.8% | 76.1 ± 1.0% | -5.9 pp | -0.026 |
| yolo26m-night | 88.9 ± 0.6% | 78.3 ± 2.9% | 87.1 ± 0.0% | 0.944 ± 0.009 | 63.1 ± 2.8% | 76.2 ± 1.4% | -6.1 pp | -0.016 |
| yolov8m | 86.7 ± 2.7% | 81.4 ± 3.8% | 93.6 ± 0.0% | 0.924 ± 0.009 | 59.9 ± 2.8% | 76.0 ± 0.6% | -8.3 pp | -0.037 |

**noc (symulacja)**

| crop | rank-1 (czytelne) | rank-1 (wszystkie) | czytelne | AUC weryf. | TAR@FAR1% | accuracy (próg app) | Δ rank-1 | Δ AUC |
|---|---|---|---|---|---|---|---|---|
| yolo26s | 49.0 ± 43.6% | 1.6 ± 1.4% | 1.6 ± 0.0% | 0.810 ± 0.057 | 2.8 ± 4.8% | 42.9 ± 43.4% | +2.0 pp | +0.072 |
| wzorcowy (GT) | 46.9 ± 5.6% | – | 100.0 ± 0.0% | 0.739 ± 0.016 | 18.2 ± 3.5% | 60.9 ± 0.2% | +0.0 pp | +0.000 |
| yolo26s-night | 43.9 ± 4.9% | 30.6 ± 2.1% | 70.0 ± 0.0% | 0.716 ± 0.042 | 9.6 ± 2.8% | 60.3 ± 2.0% | -3.0 pp | -0.023 |
| yolov8n-night | 40.9 ± 6.3% | 24.5 ± 2.2% | 60.0 ± 0.0% | 0.721 ± 0.040 | 9.2 ± 1.6% | 59.9 ± 2.8% | -6.0 pp | -0.018 |
| yolov8n | 38.5 ± 9.9% | 2.6 ± 0.6% | 6.1 ± 0.0% | 0.663 ± 0.042 | 8.9 ± 4.6% | 53.9 ± 19.6% | -8.4 pp | -0.076 |
| yolo26m-night | 38.0 ± 6.4% | 27.3 ± 3.3% | 71.7 ± 0.0% | 0.718 ± 0.014 | 8.0 ± 2.8% | 59.6 ± 2.3% | -9.0 pp | -0.020 |
| yolov8m-night | 37.2 ± 3.7% | 28.7 ± 1.1% | 77.6 ± 0.0% | 0.707 ± 0.024 | 8.1 ± 1.6% | 60.6 ± 2.7% | -9.7 pp | -0.032 |
| yolo26m | 32.7 ± 6.0% | 6.4 ± 0.7% | 18.0 ± 0.0% | 0.650 ± 0.033 | 8.9 ± 0.9% | 55.1 ± 11.5% | -14.2 pp | -0.089 |
| yolov8m | 30.9 ± 2.9% | 3.3 ± 0.5% | 9.6 ± 0.0% | 0.623 ± 0.041 | 5.5 ± 5.0% | 54.3 ± 10.0% | -16.0 pp | -0.116 |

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
