# Statystyki komponentów — Portal 2 — wnętrze ze światłem z zewnątrz (zmienne oświetlenie)

Ramka wzorcowa: szer. 3.24×, wys. 4.34× rozstawu oczu, środek -0.22× poniżej oczu (kalibracja na desktop/best, n = 175). Próbek testowych: 1038, osób w galerii-kandydatach: 29, przebiegi: 3 (różne losowania domowników). Rejestracja zawsze w dzień.

## 1. Sam model twarzy (wycinek wzorcowy z ground truth — bez wpływu YOLO)

**dzień**

| face_model | rank-1 | AUC weryf. | EER | TAR@FAR1% | TAR@FAR0,1% | DIR@FAR1% | accuracy (próg app) | bal. acc. (próg app) | FAR (próg app) | najl. bal. acc. | najl. próg | d′ | ms/twarz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VGG-Face | 90.3 ± 1.0% | 0.952 ± 0.007 | 11.9 ± 1.3% | 34.5 ± 4.4% | 10.4 ± 1.7% | 11.5 ± 1.5% | 33.2 ± 0.2% | 46.7 ± 0.4% | 96.8 ± 0.5% | 74.4 ± 2.0% | 0.385 ± 0.013 | 2.475 ± 0.093 | 58 |
| SFace | 83.8 ± 2.0% | 0.939 ± 0.005 | 14.1 ± 0.6% | 53.9 ± 2.5% | 30.3 ± 6.7% | 32.5 ± 3.9% | 35.9 ± 0.6% | 47.1 ± 0.9% | 88.9 ± 1.3% | 72.1 ± 1.3% | 0.388 ± 0.013 | 2.229 ± 0.052 | 21 |
| GhostFaceNet | 71.0 ± 1.2% | 0.808 ± 0.036 | 27.6 ± 2.1% | 20.2 ± 5.3% | 8.3 ± 1.9% | 8.2 ± 1.9% | 27.0 ± 0.6% | 37.4 ± 0.8% | 96.1 ± 0.4% | 57.6 ± 3.8% | 0.330 ± 0.005 | 1.239 ± 0.201 | 86 |
| Facenet512 | 69.6 ± 3.0% | 0.779 ± 0.029 | 28.9 ± 2.1% | 5.1 ± 1.9% | 0.7 ± 0.4% | 0.5 ± 0.2% | 56.0 ± 2.3% | 54.6 ± 2.6% | 41.0 ± 1.7% | 55.5 ± 2.7% | 0.323 ± 0.013 | 1.193 ± 0.133 | 107 |
| ArcFace | 62.2 ± 1.3% | 0.604 ± 0.044 | 42.7 ± 3.2% | 6.4 ± 2.0% | 2.1 ± 1.2% | 0.0 ± 0.0% | 21.5 ± 0.3% | 31.1 ± 0.6% | 100.0 ± 0.0% | 50.6 ± 1.1% | 0.002 ± 0.003 | 0.173 ± 0.063 | 63 |
| Facenet | 40.6 ± 1.7% | 0.608 ± 0.019 | 42.7 ± 1.7% | 5.6 ± 0.4% | 1.2 ± 0.2% | 0.4 ± 0.4% | 14.3 ± 0.6% | 20.6 ± 0.9% | 99.5 ± 0.1% | 50.2 ± 0.2% | 0.008 ± 0.008 | 0.357 ± 0.066 | 113 |

**noc (symulacja)**

| face_model | rank-1 | AUC weryf. | EER | TAR@FAR1% | TAR@FAR0,1% | DIR@FAR1% | accuracy (próg app) | bal. acc. (próg app) | FAR (próg app) | najl. bal. acc. | najl. próg | d′ | ms/twarz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFace | 26.5 ± 2.4% | 0.652 ± 0.006 | 38.5 ± 0.3% | 8.0 ± 2.3% | 1.6 ± 1.3% | 1.5 ± 1.2% | 38.0 ± 2.8% | 32.8 ± 2.1% | 50.2 ± 4.4% | 50.6 ± 0.5% | 0.427 ± 0.028 | 0.558 ± 0.039 | 22 |
| GhostFaceNet | 24.5 ± 1.0% | 0.589 ± 0.007 | 44.0 ± 0.7% | 3.6 ± 1.1% | 0.7 ± 0.2% | 0.8 ± 0.2% | 8.5 ± 0.4% | 12.3 ± 0.6% | 99.9 ± 0.1% | 50.2 ± 0.1% | 0.207 ± 0.006 | 0.328 ± 0.031 | 93 |
| ArcFace | 14.2 ± 0.7% | 0.528 ± 0.009 | 48.0 ± 0.6% | 0.7 ± 0.2% | 0.2 ± 0.3% | 0.0 ± 0.0% | 4.9 ± 0.2% | 7.1 ± 0.4% | 100.0 ± 0.0% | 50.0 ± 0.0% | 0.000 | 0.078 ± 0.066 | 60 |
| Facenet | 14.2 ± 0.4% | 0.527 ± 0.027 | 48.6 ± 1.3% | 1.6 ± 0.9% | 0.2 ± 0.2% | 0.1 ± 0.2% | 15.2 ± 6.1% | 14.2 ± 4.6% | 82.7 ± 9.3% | 50.0 ± 0.0% | 0.000 | 0.082 ± 0.072 | 100 |
| VGG-Face | 12.8 ± 1.0% | 0.559 ± 0.021 | 45.5 ± 0.9% | 0.3 ± 0.5% | 0.0 ± 0.0% | 0.0 ± 0.0% | 4.4 ± 0.3% | 6.4 ± 0.5% | 100.0 ± 0.1% | 50.0 ± 0.0% | 0.000 | 0.197 ± 0.077 | 64 |
| Facenet512 | 12.7 ± 3.1% | 0.532 ± 0.018 | 47.5 ± 1.5% | 1.0 ± 0.3% | 0.0 ± 0.0% | 0.0 ± 0.0% | 10.0 ± 1.1% | 10.5 ± 1.5% | 91.1 ± 0.7% | 50.0 ± 0.0% | 0.000 | 0.095 ± 0.068 | 93 |

![modele twarzy](charts/K1_modele_twarzy.png)

## 2. Samo YOLO (bez modelu twarzy)

**dzień**

| yolo | precyzja głowy | recall głowy | F1 głowy | recall osoby | czytelne (≥ min px) | fałsz. głowy/kl. | fałsz. na pustej kl. | IoU z ramką wzorc. | przesunięcie oczu | ms/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo26m | 93.7% | 82.3% | 87.6% | 22.7% | 80.8% | 0.055 | 0.000 | 0.742 | 0.140 | 15 |
| yolov8m | 95.2% | 71.4% | 81.6% | 9.6% | 70.4% | 0.036 | 0.000 | 0.731 | 0.147 | 11 |
| yolov8n | 99.5% | 57.5% | 72.9% | 4.2% | 56.6% | 0.003 | 0.000 | 0.752 | 0.144 | 7.755 |
| yolo26s | 98.2% | 51.8% | 67.8% | 30.7% | 51.6% | 0.010 | 0.000 | 0.745 | 0.140 | 11 |

**noc (symulacja)**

| yolo | precyzja głowy | recall głowy | F1 głowy | recall osoby | czytelne (≥ min px) | fałsz. głowy/kl. | fałsz. na pustej kl. | IoU z ramką wzorc. | przesunięcie oczu | ms/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo26m | 97.9% | 27.4% | 42.8% | 83.6% | 27.0% | 0.006 | 0.117 | 0.668 | 0.175 | 15 |
| yolov8n | 98.3% | 11.0% | 19.8% | 70.9% | 11.0% | 0.002 | 0.022 | 0.681 | 0.196 | 10 |
| yolo26s | 97.6% | 3.9% | 7.6% | 63.0% | 3.9% | 0.001 | 0.000 | 0.715 | 0.164 | 15 |
| yolov8m | 97.2% | 3.4% | 6.5% | 43.7% | 3.3% | 0.001 | 0.000 | 0.644 | 0.196 | 11 |

![YOLO](charts/K2_yolo.png)

## 3. Wpływ wycięcia YOLO na rozpoznawanie (stały model: Facenet512)

Ten sam model twarzy, różne wycinki. Wiersz „wzorcowy (GT)” to górna granica z poziomu 1; Δ = strata przez wycięcie danego YOLO. „Wszystkie” liczy próbki bez wykrytej głowy jako błąd.

**dzień**

| crop | rank-1 (czytelne) | rank-1 (wszystkie) | czytelne | AUC weryf. | TAR@FAR1% | accuracy (próg app) | Δ rank-1 | Δ AUC |
|---|---|---|---|---|---|---|---|---|
| yolov8n | 75.2 ± 2.6% | 40.4 ± 2.7% | 56.6 ± 0.0% | 0.822 ± 0.024 | 5.8 ± 2.3% | 60.8 ± 2.1% | +5.6 pp | +0.043 |
| yolo26m | 72.1 ± 3.1% | 56.4 ± 1.6% | 80.8 ± 0.0% | 0.814 ± 0.026 | 5.8 ± 2.1% | 60.8 ± 2.8% | +2.4 pp | +0.035 |
| yolov8m | 70.4 ± 1.9% | 48.5 ± 2.3% | 70.4 ± 0.0% | 0.807 ± 0.024 | 7.2 ± 4.0% | 60.5 ± 0.5% | +0.7 pp | +0.028 |
| wzorcowy (GT) | 69.6 ± 3.0% | – | 98.9 ± 0.0% | 0.779 ± 0.029 | 5.1 ± 1.9% | 56.0 ± 2.3% | +0.0 pp | +0.000 |
| yolo26s | 69.1 ± 4.7% | 33.6 ± 3.4% | 51.6 ± 0.0% | 0.791 ± 0.029 | 5.8 ± 1.4% | 55.8 ± 0.6% | -0.6 pp | +0.012 |

**noc (symulacja)**

| crop | rank-1 (czytelne) | rank-1 (wszystkie) | czytelne | AUC weryf. | TAR@FAR1% | accuracy (próg app) | Δ rank-1 | Δ AUC |
|---|---|---|---|---|---|---|---|---|
| yolov8n | 15.0 ± 7.6% | 1.6 ± 0.7% | 11.0 ± 0.0% | 0.532 ± 0.058 | 2.0 ± 1.7% | 12.0 ± 2.8% | +2.3 pp | -0.000 |
| wzorcowy (GT) | 12.7 ± 3.1% | – | 98.9 ± 0.0% | 0.532 ± 0.018 | 1.0 ± 0.3% | 10.0 ± 1.1% | +0.0 pp | +0.000 |
| yolo26m | 6.8 ± 4.4% | 1.7 ± 1.0% | 27.0 ± 0.0% | 0.498 ± 0.045 | 0.0 ± 0.0% | 12.4 ± 3.2% | -5.9 pp | -0.034 |
| yolo26s | 4.8 ± 4.2% | 0.2 ± 0.2% | 3.9 ± 0.0% | 0.519 ± 0.075 | 2.6 ± 4.4% | 4.1 ± 1.4% | -7.9 pp | -0.012 |
| yolov8m | 0.0 ± 0.0% | 0.0 ± 0.0% | 3.3 ± 0.0% | 0.472 ± 0.070 | 0.0 ± 0.0% | 12.7 ± 4.5% | -12.7 pp | -0.060 |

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
