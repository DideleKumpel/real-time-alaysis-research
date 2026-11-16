# Statystyki komponentów — Portal 1 — wnętrze, sztuczne oświetlenie

Ramka wzorcowa: szer. 3.18×, wys. 4.37× rozstawu oczu, środek -0.35× poniżej oczu (kalibracja na desktop/best, n = 249). Próbek testowych: 900, osób w galerii-kandydatach: 25, przebiegi: 3 (różne losowania domowników). Rejestracja zawsze w dzień.

## 1. Sam model twarzy (wycinek wzorcowy z ground truth — bez wpływu YOLO)

**dzień**

| face_model | rank-1 | AUC weryf. | EER | TAR@FAR1% | TAR@FAR0,1% | DIR@FAR1% | accuracy (próg app) | bal. acc. (próg app) | FAR (próg app) | najl. bal. acc. | najl. próg | d′ | ms/twarz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFace | 94.9 ± 2.0% | 0.954 ± 0.006 | 12.1 ± 0.9% | 67.5 ± 2.7% | 50.6 ± 6.5% | 52.6 ± 2.5% | 40.9 ± 0.7% | 49.8 ± 0.7% | 95.0 ± 1.5% | 80.2 ± 1.4% | 0.330 ± 0.010 | 2.487 ± 0.103 | 19 |
| VGG-Face | 91.3 ± 0.2% | 0.982 ± 0.005 | 6.9 ± 0.4% | 81.6 ± 2.3% | 68.7 ± 2.6% | 70.4 ± 2.8% | 45.3 ± 1.4% | 53.0 ± 1.1% | 85.4 ± 2.4% | 87.1 ± 1.1% | 0.452 ± 0.023 | 3.295 ± 0.054 | 48 |
| Facenet512 | 85.3 ± 2.6% | 0.961 ± 0.006 | 10.0 ± 1.3% | 63.8 ± 2.1% | 37.8 ± 8.3% | 37.4 ± 11.5% | 79.8 ± 0.5% | 78.8 ± 0.6% | 16.1 ± 0.5% | 79.0 ± 0.4% | 0.273 ± 0.025 | 2.767 ± 0.113 | 84 |
| GhostFaceNet | 77.3 ± 1.4% | 0.884 ± 0.005 | 19.5 ± 0.6% | 48.7 ± 0.6% | 32.3 ± 2.0% | 30.7 ± 3.2% | 33.5 ± 0.7% | 40.7 ± 0.8% | 95.5 ± 0.7% | 69.8 ± 0.8% | 0.392 ± 0.014 | 1.746 ± 0.041 | 93 |
| ArcFace | 71.9 ± 3.5% | 0.622 ± 0.021 | 44.0 ± 2.2% | 4.8 ± 0.8% | 1.3 ± 0.4% | 0.0 ± 0.0% | 28.7 ± 1.4% | 35.9 ± 1.8% | 100.0 ± 0.0% | 50.0 ± 0.0% | 0.000 | 0.444 ± 0.065 | 55 |
| Facenet | 61.9 ± 1.3% | 0.723 ± 0.003 | 35.4 ± 0.8% | 3.1 ± 1.0% | 0.7 ± 0.2% | 0.6 ± 0.0% | 26.6 ± 0.5% | 32.4 ± 0.6% | 96.9 ± 0.1% | 50.1 ± 0.1% | 0.017 ± 0.014 | 0.934 ± 0.027 | 85 |

**noc (symulacja)**

| face_model | rank-1 | AUC weryf. | EER | TAR@FAR1% | TAR@FAR0,1% | DIR@FAR1% | accuracy (próg app) | bal. acc. (próg app) | FAR (próg app) | najl. bal. acc. | najl. próg | d′ | ms/twarz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFace | 46.9 ± 4.3% | 0.733 ± 0.017 | 33.8 ± 1.0% | 17.7 ± 4.4% | 8.0 ± 1.3% | 7.4 ± 2.5% | 39.2 ± 3.2% | 39.1 ± 2.8% | 60.2 ± 5.3% | 55.0 ± 1.8% | 0.467 ± 0.013 | 0.919 ± 0.085 | 21 |
| VGG-Face | 36.2 ± 2.6% | 0.688 ± 0.034 | 37.1 ± 3.7% | 17.0 ± 3.5% | 8.2 ± 2.0% | 8.7 ± 2.7% | 25.7 ± 10.9% | 27.0 ± 9.0% | 79.3 ± 18.3% | 54.3 ± 1.6% | 0.515 ± 0.025 | 0.752 ± 0.108 | 60 |
| GhostFaceNet | 25.1 ± 0.8% | 0.632 ± 0.015 | 40.6 ± 0.7% | 4.7 ± 0.5% | 1.2 ± 0.2% | 0.6 ± 0.6% | 13.1 ± 5.1% | 14.9 ± 4.1% | 93.8 ± 9.1% | 50.3 ± 0.4% | 0.250 ± 0.223 | 0.497 ± 0.063 | 102 |
| ArcFace | 14.9 ± 1.4% | 0.538 ± 0.007 | 46.0 ± 1.6% | 1.8 ± 0.2% | 0.1 ± 0.2% | 0.0 ± 0.0% | 6.0 ± 0.6% | 7.5 ± 0.7% | 100.0 ± 0.0% | 50.0 ± 0.0% | 0.000 | 0.048 ± 0.040 | 65 |
| Facenet512 | 13.8 ± 1.9% | 0.551 ± 0.002 | 46.3 ± 0.2% | 3.0 ± 1.7% | 0.8 ± 1.2% | 1.0 ± 1.5% | 17.9 ± 4.2% | 16.7 ± 3.2% | 77.3 ± 8.2% | 50.4 ± 0.5% | 0.072 ± 0.066 | 0.171 ± 0.017 | 96 |
| Facenet | 11.6 ± 2.2% | 0.500 ± 0.023 | 49.3 ± 1.7% | 2.9 ± 0.3% | 0.6 ± 0.0% | 0.6 ± 0.0% | 5.6 ± 1.7% | 6.5 ± 1.6% | 97.8 ± 2.1% | 50.0 ± 0.0% | 0.000 | 0.063 ± 0.020 | 100 |

![modele twarzy](charts/K1_modele_twarzy.png)

## 2. Samo YOLO (bez modelu twarzy)

**dzień**

| yolo | precyzja głowy | recall głowy | F1 głowy | recall osoby | czytelne (≥ min px) | fałsz. głowy/kl. | fałsz. na pustej kl. | IoU z ramką wzorc. | przesunięcie oczu | ms/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov8m | 98.6% | 94.8% | 96.7% | 10.0% | 93.6% | 0.013 | 0.000 | 0.673 | 0.191 | 12 |
| yolo26m | 85.5% | 95.8% | 90.4% | 21.8% | 94.2% | 0.162 | 0.200 | 0.674 | 0.194 | 16 |
| yolo26s | 98.3% | 82.8% | 89.9% | 11.2% | 82.8% | 0.014 | 0.000 | 0.701 | 0.182 | 11 |
| yolov8n | 99.7% | 73.4% | 84.6% | 9.2% | 73.4% | 0.002 | 0.000 | 0.694 | 0.182 | 8.954 |

**noc (symulacja)**

| yolo | precyzja głowy | recall głowy | F1 głowy | recall osoby | czytelne (≥ min px) | fałsz. głowy/kl. | fałsz. na pustej kl. | IoU z ramką wzorc. | przesunięcie oczu | ms/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo26m | 99.4% | 18.0% | 30.5% | 32.8% | 18.0% | 0.001 | 0.033 | 0.578 | 0.203 | 15 |
| yolov8m | 100.0% | 9.6% | 17.4% | 5.2% | 9.6% | 0.000 | 0.000 | 0.627 | 0.204 | 12 |
| yolov8n | 100.0% | 6.1% | 11.5% | 27.7% | 6.1% | 0.000 | 0.022 | 0.674 | 0.171 | 9.343 |
| yolo26s | 100.0% | 1.6% | 3.1% | 22.2% | 1.6% | 0.000 | 0.000 | 0.683 | 0.159 | 13 |

![YOLO](charts/K2_yolo.png)

## 3. Wpływ wycięcia YOLO na rozpoznawanie (stały model: Facenet512)

Ten sam model twarzy, różne wycinki. Wiersz „wzorcowy (GT)” to górna granica z poziomu 1; Δ = strata przez wycięcie danego YOLO. „Wszystkie” liczy próbki bez wykrytej głowy jako błąd.

**dzień**

| crop | rank-1 (czytelne) | rank-1 (wszystkie) | czytelne | AUC weryf. | TAR@FAR1% | accuracy (próg app) | Δ rank-1 | Δ AUC |
|---|---|---|---|---|---|---|---|---|
| yolov8n | 93.8 ± 1.9% | 69.7 ± 4.2% | 73.4 ± 0.0% | 0.980 ± 0.010 | 85.1 ± 1.7% | 87.8 ± 1.9% | +8.5 pp | +0.019 |
| yolo26s | 89.3 ± 0.8% | 74.4 ± 1.2% | 82.8 ± 0.0% | 0.966 ± 0.005 | 77.1 ± 2.0% | 82.7 ± 2.1% | +4.1 pp | +0.006 |
| yolo26m | 87.4 ± 1.7% | 82.8 ± 2.6% | 94.2 ± 0.0% | 0.959 ± 0.010 | 75.3 ± 1.3% | 84.7 ± 1.1% | +2.1 pp | -0.001 |
| yolov8m | 86.0 ± 2.4% | 80.7 ± 3.1% | 93.6 ± 0.0% | 0.954 ± 0.014 | 72.0 ± 4.5% | 81.9 ± 1.0% | +0.7 pp | -0.006 |
| wzorcowy (GT) | 85.3 ± 2.6% | – | 100.0 ± 0.0% | 0.961 ± 0.006 | 63.8 ± 2.1% | 79.8 ± 0.5% | +0.0 pp | +0.000 |

**noc (symulacja)**

| crop | rank-1 (czytelne) | rank-1 (wszystkie) | czytelne | AUC weryf. | TAR@FAR1% | accuracy (próg app) | Δ rank-1 | Δ AUC |
|---|---|---|---|---|---|---|---|---|
| wzorcowy (GT) | 13.8 ± 1.9% | – | 100.0 ± 0.0% | 0.551 ± 0.002 | 3.0 ± 1.7% | 17.9 ± 4.2% | +0.0 pp | +0.000 |
| yolov8m | 9.7 ± 8.9% | 0.9 ± 0.6% | 9.6 ± 0.0% | 0.492 ± 0.065 | 4.0 ± 5.3% | 48.8 ± 13.7% | -4.1 pp | -0.059 |
| yolo26s | 8.6 ± 8.3% | 0.3 ± 0.3% | 1.6 ± 0.0% | 0.594 ± 0.246 | 5.8 ± 5.0% | 16.7 ± 10.9% | -5.2 pp | +0.043 |
| yolo26m | 6.2 ± 2.5% | 1.3 ± 0.8% | 18.0 ± 0.0% | 0.454 ± 0.024 | 1.0 ± 0.9% | 49.0 ± 15.5% | -7.6 pp | -0.097 |
| yolov8n | 5.2 ± 4.9% | 0.5 ± 0.4% | 6.1 ± 0.0% | 0.389 ± 0.042 | 3.2 ± 3.2% | 26.1 ± 13.4% | -8.6 pp | -0.163 |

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
