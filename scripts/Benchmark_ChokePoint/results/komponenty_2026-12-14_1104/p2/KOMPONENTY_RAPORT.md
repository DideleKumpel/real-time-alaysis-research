# Statystyki komponentów — Portal 2 — wnętrze ze światłem z zewnątrz (zmienne oświetlenie)

Ramka wzorcowa: szer. 3.05×, wys. 4.19× rozstawu oczu, środek -0.21× poniżej oczu (kalibracja na desktop/yolo26m, n = 259). Próbek testowych: 1038, osób w galerii-kandydatach: 29, przebiegi: 3 (różne losowania domowników). Rejestracja zawsze w dzień.

## 1. Sam model twarzy (wycinek wzorcowy z ground truth — bez wpływu YOLO)

**dzień**

| face_model | rank-1 | AUC weryf. | EER | TAR@FAR1% | TAR@FAR0,1% | DIR@FAR1% | accuracy (próg app) | bal. acc. (próg app) | FAR (próg app) | najl. bal. acc. | najl. próg | d′ | ms/twarz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VGG-Face | 91.3 ± 0.5% | 0.959 ± 0.006 | 10.7 ± 1.0% | 37.6 ± 2.0% | 13.9 ± 5.1% | 12.7 ± 3.8% | 34.0 ± 0.5% | 47.6 ± 0.0% | 96.2 ± 0.6% | 76.0 ± 2.0% | 0.402 ± 0.028 | 2.616 ± 0.104 | 47 |
| SFace | 85.3 ± 1.2% | 0.948 ± 0.004 | 12.7 ± 0.8% | 57.8 ± 1.4% | 33.9 ± 2.2% | 34.3 ± 5.2% | 77.5 ± 1.2% | 68.2 ± 2.3% | 1.9 ± 1.6% | 74.7 ± 0.5% | 0.413 ± 0.013 | 2.354 ± 0.040 | 19 |
| GhostFaceNet | 73.7 ± 2.9% | 0.831 ± 0.039 | 25.6 ± 3.6% | 20.9 ± 4.9% | 9.0 ± 2.5% | 8.8 ± 2.2% | 28.0 ± 1.5% | 38.9 ± 2.0% | 96.0 ± 1.0% | 58.5 ± 4.3% | 0.330 ± 0.017 | 1.351 ± 0.221 | 81 |
| Facenet512 | 72.9 ± 2.4% | 0.806 ± 0.026 | 26.1 ± 2.3% | 4.8 ± 1.0% | 0.7 ± 0.3% | 0.5 ± 0.2% | 58.9 ± 2.5% | 56.8 ± 2.6% | 36.3 ± 2.3% | 57.9 ± 2.3% | 0.330 ± 0.026 | 1.326 ± 0.135 | 90 |
| ArcFace | 65.3 ± 1.9% | 0.605 ± 0.043 | 42.6 ± 3.1% | 6.8 ± 2.6% | 2.7 ± 0.9% | 0.0 ± 0.0% | 22.5 ± 0.4% | 32.6 ± 1.0% | 100.0 ± 0.0% | 50.6 ± 1.1% | 0.002 ± 0.003 | 0.189 ± 0.069 | 53 |
| Facenet | 42.0 ± 5.0% | 0.605 ± 0.023 | 43.6 ± 1.9% | 5.5 ± 0.9% | 1.1 ± 0.6% | 0.5 ± 0.6% | 14.7 ± 1.8% | 21.2 ± 2.5% | 99.7 ± 0.3% | 50.3 ± 0.3% | 0.010 ± 0.010 | 0.368 ± 0.095 | 92 |

**noc (symulacja)**

| face_model | rank-1 | AUC weryf. | EER | TAR@FAR1% | TAR@FAR0,1% | DIR@FAR1% | accuracy (próg app) | bal. acc. (próg app) | FAR (próg app) | najl. bal. acc. | najl. próg | d′ | ms/twarz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GhostFaceNet | 24.0 ± 2.2% | 0.594 ± 0.004 | 43.2 ± 0.9% | 3.3 ± 1.4% | 0.9 ± 0.4% | 0.9 ± 0.3% | 8.4 ± 0.7% | 12.1 ± 1.1% | 99.8 ± 0.1% | 50.3 ± 0.3% | 0.150 ± 0.130 | 0.347 ± 0.007 | 82 |
| SFace | 23.5 ± 1.8% | 0.646 ± 0.005 | 39.0 ± 0.6% | 7.2 ± 1.2% | 1.7 ± 0.5% | 1.5 ± 0.5% | 65.5 ± 0.4% | 50.0 ± 0.0% | 0.0 ± 0.0% | 50.5 ± 0.3% | 0.472 ± 0.018 | 0.542 ± 0.021 | 19 |
| Facenet | 13.6 ± 3.1% | 0.528 ± 0.028 | 49.2 ± 1.6% | 2.1 ± 0.7% | 0.3 ± 0.0% | 0.0 ± 0.0% | 14.6 ± 6.3% | 13.6 ± 5.7% | 83.3 ± 7.8% | 50.0 ± 0.0% | 0.000 | 0.085 ± 0.077 | 87 |
| VGG-Face | 13.0 ± 1.0% | 0.561 ± 0.022 | 45.8 ± 1.0% | 0.2 ± 0.2% | 0.0 ± 0.0% | 0.0 ± 0.0% | 4.5 ± 0.4% | 6.5 ± 0.5% | 100.0 ± 0.0% | 50.0 ± 0.0% | 0.000 | 0.207 ± 0.080 | 47 |
| Facenet512 | 12.9 ± 3.2% | 0.539 ± 0.014 | 46.5 ± 1.5% | 1.4 ± 1.0% | 0.3 ± 0.0% | 0.0 ± 0.0% | 11.7 ± 1.8% | 11.9 ± 2.0% | 88.7 ± 1.5% | 50.0 ± 0.0% | 0.000 | 0.109 ± 0.055 | 87 |
| ArcFace | 11.3 ± 0.5% | 0.525 ± 0.014 | 47.6 ± 0.5% | 1.1 ± 0.3% | 0.0 ± 0.0% | 0.0 ± 0.0% | 3.9 ± 0.2% | 5.6 ± 0.3% | 100.0 ± 0.0% | 50.0 ± 0.0% | 0.000 | 0.079 ± 0.034 | 52 |

![modele twarzy](charts/K1_modele_twarzy.png)

## 2. Samo YOLO (bez modelu twarzy)

**dzień**

| yolo | precyzja głowy | recall głowy | F1 głowy | recall osoby | czytelne (≥ min px) | fałsz. głowy/kl. | fałsz. na pustej kl. | IoU z ramką wzorc. | przesunięcie oczu | ms/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov8n | 90.3% | 100.0% | 94.9% | 99.9% | 98.4% | 0.108 | 0.000 | 0.734 | 0.119 | 8.805 |
| yolov8n-night | 90.2% | 100.0% | 94.8% | 100.0% | 98.4% | 0.109 | 0.000 | 0.736 | 0.120 | 7.658 |
| yolov8m-night | 89.4% | 100.0% | 94.4% | 100.0% | 98.5% | 0.118 | 0.000 | 0.733 | 0.120 | 12 |
| yolov8m | 89.3% | 100.0% | 94.4% | 99.9% | 98.6% | 0.119 | 0.000 | 0.734 | 0.119 | 11 |
| yolo26m-night | 89.5% | 99.7% | 94.3% | 99.5% | 97.5% | 0.118 | 0.000 | 0.741 | 0.118 | 13 |
| yolo26m | 89.2% | 99.8% | 94.2% | 99.8% | 97.4% | 0.121 | 0.000 | 0.744 | 0.125 | 14 |
| yolo26s-night | 88.8% | 99.5% | 93.9% | 99.4% | 97.8% | 0.125 | 0.000 | 0.689 | 0.106 | 12 |
| yolo26s | 88.8% | 99.3% | 93.8% | 99.7% | 97.2% | 0.125 | 0.000 | 0.712 | 0.110 | 11 |

**noc (symulacja)**

| yolo | precyzja głowy | recall głowy | F1 głowy | recall osoby | czytelne (≥ min px) | fałsz. głowy/kl. | fałsz. na pustej kl. | IoU z ramką wzorc. | przesunięcie oczu | ms/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov8m-night | 94.0% | 100.0% | 96.9% | 99.9% | 98.9% | 0.064 | 0.000 | 0.732 | 0.126 | 16 |
| yolov8n-night | 94.3% | 99.1% | 96.7% | 99.2% | 98.2% | 0.060 | 0.000 | 0.726 | 0.125 | 13 |
| yolo26s-night | 94.0% | 99.2% | 96.5% | 99.4% | 98.4% | 0.064 | 0.000 | 0.714 | 0.115 | 26 |
| yolo26m-night | 93.3% | 98.7% | 95.9% | 99.5% | 97.3% | 0.070 | 0.017 | 0.734 | 0.128 | 14 |
| yolov8m | 98.5% | 83.6% | 90.5% | 87.7% | 83.0% | 0.013 | 0.000 | 0.687 | 0.140 | 24 |
| yolo26s | 96.9% | 81.3% | 88.4% | 83.8% | 80.8% | 0.026 | 0.000 | 0.678 | 0.125 | 19 |
| yolo26m | 97.4% | 80.0% | 87.8% | 85.9% | 79.1% | 0.021 | 0.000 | 0.687 | 0.144 | 14 |
| yolov8n | 98.6% | 66.9% | 79.7% | 83.7% | 66.7% | 0.010 | 0.000 | 0.700 | 0.131 | 14 |

**Efekt fine-tuningu nocnego — samo YOLO** (model bazowy → wersja `-night`, te same klatki):

| Warunki | Model bazowy → nocny | Recall głowy | Głowa czytelna | Fałszywe głowy / kl. |
|---|---|---|---|---|
| dzień | yolo26m → yolo26m-night | 99.8 → 99.7% (-0.1 pp) | 97.4 → 97.5% (+0.1 pp) | 0.121 → 0.118 (-0.004) |
| dzień | yolo26s → yolo26s-night | 99.3 → 99.5% (+0.2 pp) | 97.2 → 97.8% (+0.6 pp) | 0.125 → 0.125 (+0.000) |
| dzień | yolov8m → yolov8m-night | 100.0 → 100.0% (+0.0 pp) | 98.6 → 98.5% (-0.1 pp) | 0.119 → 0.118 (-0.001) |
| dzień | yolov8n → yolov8n-night | 100.0 → 100.0% (+0.0 pp) | 98.4 → 98.4% (+0.0 pp) | 0.108 → 0.109 (+0.001) |
| noc (symulacja) | yolo26m → yolo26m-night | 80.0 → 98.7% (+18.7 pp) | 79.1 → 97.3% (+18.2 pp) | 0.021 → 0.070 (+0.049) |
| noc (symulacja) | yolo26s → yolo26s-night | 81.3 → 99.2% (+17.9 pp) | 80.8 → 98.4% (+17.5 pp) | 0.026 → 0.064 (+0.038) |
| noc (symulacja) | yolov8m → yolov8m-night | 83.6 → 100.0% (+16.4 pp) | 83.0 → 98.9% (+15.9 pp) | 0.013 → 0.064 (+0.051) |
| noc (symulacja) | yolov8n → yolov8n-night | 66.9 → 99.1% (+32.3 pp) | 66.7 → 98.2% (+31.5 pp) | 0.010 → 0.060 (+0.050) |

![YOLO](charts/K2_yolo.png)

## 3. Wpływ wycięcia YOLO na rozpoznawanie (stały model: SFace)

Ten sam model twarzy, różne wycinki. Wiersz „wzorcowy (GT)” to górna granica z poziomu 1; Δ = strata przez wycięcie danego YOLO. „Wszystkie” liczy próbki bez wykrytej głowy jako błąd.

**dzień**

| crop | rank-1 (czytelne) | rank-1 (wszystkie) | czytelne | AUC weryf. | TAR@FAR1% | accuracy (próg app) | Δ rank-1 | Δ AUC |
|---|---|---|---|---|---|---|---|---|
| yolo26m-night | 87.1 ± 3.4% | 85.6 ± 3.0% | 97.5 ± 0.0% | 0.947 ± 0.011 | 51.7 ± 3.3% | 76.4 ± 1.9% | +1.8 pp | -0.001 |
| yolov8n-night | 86.2 ± 3.6% | 85.1 ± 3.2% | 98.4 ± 0.0% | 0.933 ± 0.009 | 45.1 ± 3.0% | 76.1 ± 1.4% | +0.8 pp | -0.015 |
| yolo26m | 85.7 ± 3.7% | 83.8 ± 3.1% | 97.4 ± 0.0% | 0.932 ± 0.009 | 45.9 ± 3.2% | 76.1 ± 1.7% | +0.4 pp | -0.015 |
| yolov8m-night | 85.6 ± 5.2% | 84.7 ± 4.7% | 98.5 ± 0.0% | 0.936 ± 0.010 | 52.2 ± 2.7% | 76.5 ± 1.9% | +0.3 pp | -0.011 |
| wzorcowy (GT) | 85.3 ± 1.2% | – | 98.5 ± 0.0% | 0.948 ± 0.004 | 57.8 ± 1.4% | 77.5 ± 1.2% | +0.0 pp | +0.000 |
| yolov8n | 85.3 ± 2.6% | 84.4 ± 2.2% | 98.4 ± 0.0% | 0.933 ± 0.003 | 45.3 ± 3.0% | 75.9 ± 0.9% | -0.0 pp | -0.014 |
| yolo26s | 84.8 ± 3.7% | 82.7 ± 3.4% | 97.2 ± 0.0% | 0.946 ± 0.009 | 55.2 ± 1.4% | 77.4 ± 1.1% | -0.6 pp | -0.002 |
| yolov8m | 83.7 ± 5.2% | 82.7 ± 4.6% | 98.6 ± 0.0% | 0.930 ± 0.015 | 45.7 ± 4.4% | 76.4 ± 1.8% | -1.7 pp | -0.018 |
| yolo26s-night | 81.9 ± 6.8% | 80.5 ± 6.5% | 97.8 ± 0.0% | 0.945 ± 0.011 | 52.6 ± 2.0% | 77.4 ± 0.6% | -3.4 pp | -0.002 |

**noc (symulacja)**

| crop | rank-1 (czytelne) | rank-1 (wszystkie) | czytelne | AUC weryf. | TAR@FAR1% | accuracy (próg app) | Δ rank-1 | Δ AUC |
|---|---|---|---|---|---|---|---|---|
| yolov8m-night | 29.9 ± 1.8% | 29.6 ± 1.7% | 98.9 ± 0.0% | 0.656 ± 0.024 | 5.6 ± 1.3% | 65.5 ± 0.3% | +6.4 pp | +0.009 |
| yolov8n-night | 27.4 ± 4.9% | 26.9 ± 4.5% | 98.2 ± 0.0% | 0.654 ± 0.018 | 5.7 ± 1.6% | 65.6 ± 0.4% | +4.0 pp | +0.008 |
| yolo26m-night | 27.0 ± 3.6% | 26.3 ± 3.3% | 97.3 ± 0.0% | 0.664 ± 0.020 | 5.0 ± 0.4% | 65.6 ± 0.3% | +3.6 pp | +0.017 |
| yolo26s-night | 26.1 ± 2.3% | 25.7 ± 2.1% | 98.4 ± 0.0% | 0.657 ± 0.021 | 5.3 ± 1.0% | 65.6 ± 0.3% | +2.6 pp | +0.011 |
| wzorcowy (GT) | 23.5 ± 1.8% | – | 98.5 ± 0.0% | 0.646 ± 0.005 | 7.2 ± 1.2% | 65.5 ± 0.4% | +0.0 pp | +0.000 |
| yolo26s | 22.0 ± 4.4% | 17.7 ± 2.8% | 80.8 ± 0.0% | 0.626 ± 0.031 | 4.1 ± 2.1% | 65.6 ± 1.2% | -1.5 pp | -0.020 |
| yolo26m | 21.2 ± 3.0% | 16.5 ± 1.6% | 79.1 ± 0.0% | 0.627 ± 0.024 | 1.9 ± 1.3% | 65.9 ± 1.4% | -2.3 pp | -0.019 |
| yolov8n | 19.4 ± 3.2% | 12.7 ± 1.5% | 66.7 ± 0.0% | 0.612 ± 0.036 | 2.8 ± 0.8% | 66.1 ± 1.7% | -4.0 pp | -0.034 |
| yolov8m | 19.1 ± 0.6% | 15.6 ± 1.1% | 83.0 ± 0.0% | 0.611 ± 0.014 | 3.0 ± 0.9% | 66.0 ± 1.6% | -4.4 pp | -0.035 |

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
