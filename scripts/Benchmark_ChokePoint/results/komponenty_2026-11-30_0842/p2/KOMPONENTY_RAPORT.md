# Statystyki komponentów — Portal 2 — wnętrze ze światłem z zewnątrz (zmienne oświetlenie)

Ramka wzorcowa: szer. 3.05×, wys. 4.19× rozstawu oczu, środek -0.21× poniżej oczu (kalibracja na desktop/yolo26m, n = 259). Próbek testowych: 1038, osób w galerii-kandydatach: 29, przebiegi: 3 (różne losowania domowników). Rejestracja zawsze w dzień.

## 1. Sam model twarzy (wycinek wzorcowy z ground truth — bez wpływu YOLO)

**dzień**

| face_model | rank-1 | AUC weryf. | EER | TAR@FAR1% | TAR@FAR0,1% | DIR@FAR1% | accuracy (próg app) | bal. acc. (próg app) | FAR (próg app) | najl. bal. acc. | najl. próg | d′ | ms/twarz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VGG-Face | 91.3 ± 0.5% | 0.959 ± 0.006 | 10.7 ± 1.0% | 37.6 ± 2.0% | 13.9 ± 5.1% | 12.7 ± 3.8% | 34.0 ± 0.5% | 47.6 ± 0.0% | 96.2 ± 0.6% | 76.0 ± 2.0% | 0.402 ± 0.028 | 2.616 ± 0.104 | 47 |
| SFace | 85.3 ± 1.2% | 0.948 ± 0.004 | 12.7 ± 0.8% | 57.8 ± 1.4% | 33.9 ± 2.2% | 34.3 ± 5.2% | 77.5 ± 1.2% | 68.2 ± 2.3% | 1.9 ± 1.6% | 74.7 ± 0.5% | 0.413 ± 0.013 | 2.354 ± 0.040 | 18 |
| GhostFaceNet | 73.7 ± 2.9% | 0.831 ± 0.039 | 25.6 ± 3.6% | 20.9 ± 4.9% | 9.0 ± 2.5% | 8.8 ± 2.2% | 28.0 ± 1.5% | 38.9 ± 2.0% | 96.0 ± 1.0% | 58.5 ± 4.3% | 0.330 ± 0.017 | 1.351 ± 0.221 | 80 |
| Facenet512 | 72.9 ± 2.4% | 0.806 ± 0.026 | 26.1 ± 2.3% | 4.8 ± 1.0% | 0.7 ± 0.3% | 0.5 ± 0.2% | 58.9 ± 2.5% | 56.8 ± 2.6% | 36.3 ± 2.3% | 57.9 ± 2.3% | 0.330 ± 0.026 | 1.326 ± 0.135 | 84 |
| ArcFace | 65.3 ± 1.9% | 0.605 ± 0.043 | 42.6 ± 3.1% | 6.8 ± 2.6% | 2.7 ± 0.9% | 0.0 ± 0.0% | 22.5 ± 0.4% | 32.6 ± 1.0% | 100.0 ± 0.0% | 50.6 ± 1.1% | 0.002 ± 0.003 | 0.189 ± 0.069 | 49 |
| Facenet | 42.0 ± 5.0% | 0.605 ± 0.023 | 43.6 ± 1.9% | 5.5 ± 0.9% | 1.1 ± 0.6% | 0.5 ± 0.6% | 14.7 ± 1.8% | 21.2 ± 2.5% | 99.7 ± 0.3% | 50.3 ± 0.3% | 0.010 ± 0.010 | 0.368 ± 0.095 | 83 |

**noc (symulacja)**

| face_model | rank-1 | AUC weryf. | EER | TAR@FAR1% | TAR@FAR0,1% | DIR@FAR1% | accuracy (próg app) | bal. acc. (próg app) | FAR (próg app) | najl. bal. acc. | najl. próg | d′ | ms/twarz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GhostFaceNet | 24.0 ± 2.2% | 0.594 ± 0.004 | 43.2 ± 0.9% | 3.3 ± 1.4% | 0.9 ± 0.4% | 0.9 ± 0.3% | 8.4 ± 0.7% | 12.1 ± 1.1% | 99.8 ± 0.1% | 50.3 ± 0.3% | 0.150 ± 0.130 | 0.347 ± 0.007 | 82 |
| SFace | 23.5 ± 1.8% | 0.646 ± 0.005 | 39.0 ± 0.6% | 7.2 ± 1.2% | 1.7 ± 0.5% | 1.5 ± 0.5% | 65.5 ± 0.4% | 50.0 ± 0.0% | 0.0 ± 0.0% | 50.5 ± 0.3% | 0.472 ± 0.018 | 0.542 ± 0.021 | 18 |
| Facenet | 13.6 ± 3.1% | 0.528 ± 0.028 | 49.2 ± 1.6% | 2.1 ± 0.7% | 0.3 ± 0.0% | 0.0 ± 0.0% | 14.6 ± 6.3% | 13.6 ± 5.7% | 83.3 ± 7.8% | 50.0 ± 0.0% | 0.000 | 0.085 ± 0.077 | 84 |
| VGG-Face | 13.0 ± 1.0% | 0.561 ± 0.022 | 45.8 ± 1.0% | 0.2 ± 0.2% | 0.0 ± 0.0% | 0.0 ± 0.0% | 4.5 ± 0.4% | 6.5 ± 0.5% | 100.0 ± 0.0% | 50.0 ± 0.0% | 0.000 | 0.207 ± 0.080 | 50 |
| Facenet512 | 12.9 ± 3.2% | 0.539 ± 0.014 | 46.5 ± 1.5% | 1.4 ± 1.0% | 0.3 ± 0.0% | 0.0 ± 0.0% | 11.7 ± 1.8% | 11.9 ± 2.0% | 88.7 ± 1.5% | 50.0 ± 0.0% | 0.000 | 0.109 ± 0.055 | 84 |
| ArcFace | 11.3 ± 0.5% | 0.525 ± 0.014 | 47.6 ± 0.5% | 1.1 ± 0.3% | 0.0 ± 0.0% | 0.0 ± 0.0% | 3.9 ± 0.2% | 5.6 ± 0.3% | 100.0 ± 0.0% | 50.0 ± 0.0% | 0.000 | 0.079 ± 0.034 | 50 |

![modele twarzy](charts/K1_modele_twarzy.png)

## 2. Samo YOLO (bez modelu twarzy)

**dzień**

| yolo | precyzja głowy | recall głowy | F1 głowy | recall osoby | czytelne (≥ min px) | fałsz. głowy/kl. | fałsz. na pustej kl. | IoU z ramką wzorc. | przesunięcie oczu | ms/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo26m | 93.7% | 82.3% | 87.6% | 22.7% | 80.8% | 0.055 | 0.000 | 0.742 | 0.140 | 10 |
| yolo26m-night | 96.8% | 75.2% | 84.7% | 12.1% | 74.0% | 0.025 | 0.000 | 0.743 | 0.144 | 13 |
| yolov8m-night | 95.0% | 75.2% | 84.0% | 6.2% | 73.7% | 0.039 | 0.000 | 0.737 | 0.144 | 11 |
| yolov8m | 95.2% | 71.4% | 81.6% | 9.6% | 70.4% | 0.036 | 0.000 | 0.729 | 0.147 | 11 |
| yolov8n-night | 99.7% | 64.8% | 78.6% | 4.4% | 64.2% | 0.002 | 0.000 | 0.748 | 0.140 | 7.967 |
| yolov8n | 99.5% | 57.5% | 72.9% | 4.2% | 56.6% | 0.003 | 0.000 | 0.747 | 0.144 | 7.969 |
| yolo26s-night | 94.5% | 54.8% | 69.4% | 33.2% | 54.8% | 0.032 | 0.000 | 0.729 | 0.147 | 11 |
| yolo26s | 98.2% | 51.8% | 67.8% | 30.7% | 51.6% | 0.010 | 0.000 | 0.730 | 0.140 | 11 |

**noc (symulacja)**

| yolo | precyzja głowy | recall głowy | F1 głowy | recall osoby | czytelne (≥ min px) | fałsz. głowy/kl. | fałsz. na pustej kl. | IoU z ramką wzorc. | przesunięcie oczu | ms/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo26m-night | 100.0% | 60.6% | 75.5% | 33.5% | 60.2% | 0.000 | 0.006 | 0.723 | 0.149 | 14 |
| yolov8m-night | 98.5% | 55.2% | 70.7% | 19.7% | 54.3% | 0.009 | 0.050 | 0.712 | 0.159 | 13 |
| yolov8n-night | 100.0% | 38.1% | 55.1% | 11.8% | 38.1% | 0.000 | 0.000 | 0.728 | 0.159 | 12 |
| yolo26s-night | 96.5% | 34.1% | 50.4% | 41.5% | 34.1% | 0.013 | 0.028 | 0.717 | 0.159 | 24 |
| yolo26m | 97.9% | 27.4% | 42.8% | 83.6% | 27.0% | 0.006 | 0.117 | 0.673 | 0.175 | 14 |
| yolov8n | 98.3% | 11.0% | 19.8% | 70.9% | 11.0% | 0.002 | 0.022 | 0.694 | 0.196 | 13 |
| yolo26s | 97.6% | 3.9% | 7.6% | 63.0% | 3.9% | 0.001 | 0.000 | 0.720 | 0.164 | 24 |
| yolov8m | 97.2% | 3.4% | 6.5% | 43.7% | 3.3% | 0.001 | 0.000 | 0.654 | 0.196 | 13 |

**Efekt fine-tuningu nocnego — samo YOLO** (model bazowy → wersja `-night`, te same klatki):

| Warunki | Model bazowy → nocny | Recall głowy | Głowa czytelna | Fałszywe głowy / kl. |
|---|---|---|---|---|
| dzień | yolo26m → yolo26m-night | 82.3 → 75.2% (-7.0 pp) | 80.8 → 74.0% (-6.8 pp) | 0.055 → 0.025 (-0.030) |
| dzień | yolo26s → yolo26s-night | 51.8 → 54.8% (+3.0 pp) | 51.6 → 54.8% (+3.2 pp) | 0.010 → 0.032 (+0.022) |
| dzień | yolov8m → yolov8m-night | 71.4 → 75.2% (+3.9 pp) | 70.4 → 73.7% (+3.3 pp) | 0.036 → 0.039 (+0.004) |
| dzień | yolov8n → yolov8n-night | 57.5 → 64.8% (+7.3 pp) | 56.6 → 64.2% (+7.6 pp) | 0.003 → 0.002 (-0.001) |
| noc (symulacja) | yolo26m → yolo26m-night | 27.4 → 60.6% (+33.2 pp) | 27.0 → 60.2% (+33.2 pp) | 0.006 → 0.000 (-0.006) |
| noc (symulacja) | yolo26s → yolo26s-night | 3.9 → 34.1% (+30.2 pp) | 3.9 → 34.1% (+30.2 pp) | 0.001 → 0.013 (+0.012) |
| noc (symulacja) | yolov8m → yolov8m-night | 3.4 → 55.2% (+51.8 pp) | 3.3 → 54.3% (+51.1 pp) | 0.001 → 0.009 (+0.008) |
| noc (symulacja) | yolov8n → yolov8n-night | 11.0 → 38.1% (+27.1 pp) | 11.0 → 38.1% (+27.1 pp) | 0.002 → 0.000 (-0.002) |

![YOLO](charts/K2_yolo.png)

## 3. Wpływ wycięcia YOLO na rozpoznawanie (stały model: SFace)

Ten sam model twarzy, różne wycinki. Wiersz „wzorcowy (GT)” to górna granica z poziomu 1; Δ = strata przez wycięcie danego YOLO. „Wszystkie” liczy próbki bez wykrytej głowy jako błąd.

**dzień**

| crop | rank-1 (czytelne) | rank-1 (wszystkie) | czytelne | AUC weryf. | TAR@FAR1% | accuracy (próg app) | Δ rank-1 | Δ AUC |
|---|---|---|---|---|---|---|---|---|
| yolov8n | 91.3 ± 3.2% | 49.1 ± 3.3% | 56.6 ± 0.0% | 0.962 ± 0.003 | 59.5 ± 5.1% | 81.9 ± 0.9% | +6.0 pp | +0.015 |
| yolov8n-night | 90.6 ± 1.0% | 56.6 ± 1.7% | 64.2 ± 0.0% | 0.956 ± 0.003 | 54.0 ± 4.9% | 79.8 ± 1.5% | +5.3 pp | +0.009 |
| yolo26s | 90.4 ± 4.7% | 44.0 ± 3.3% | 51.6 ± 0.0% | 0.957 ± 0.008 | 62.6 ± 4.4% | 80.9 ± 2.5% | +5.0 pp | +0.010 |
| yolov8m-night | 88.6 ± 5.0% | 63.7 ± 3.4% | 73.7 ± 0.0% | 0.939 ± 0.015 | 54.2 ± 4.3% | 78.7 ± 2.6% | +3.2 pp | -0.008 |
| yolo26m-night | 87.5 ± 7.1% | 61.6 ± 0.9% | 74.0 ± 0.0% | 0.945 ± 0.017 | 51.1 ± 5.8% | 78.0 ± 2.9% | +2.1 pp | -0.002 |
| yolov8m | 86.6 ± 4.9% | 59.6 ± 0.7% | 70.4 ± 0.0% | 0.944 ± 0.012 | 49.4 ± 2.7% | 77.0 ± 1.1% | +1.3 pp | -0.004 |
| yolo26m | 86.5 ± 4.2% | 67.7 ± 1.6% | 80.8 ± 0.0% | 0.940 ± 0.016 | 49.0 ± 2.0% | 77.2 ± 1.0% | +1.1 pp | -0.007 |
| wzorcowy (GT) | 85.3 ± 1.2% | – | 98.5 ± 0.0% | 0.948 ± 0.004 | 57.8 ± 1.4% | 77.5 ± 1.2% | +0.0 pp | +0.000 |
| yolo26s-night | 84.7 ± 2.6% | 45.8 ± 1.4% | 54.8 ± 0.0% | 0.931 ± 0.008 | 50.1 ± 2.6% | 78.4 ± 0.5% | -0.7 pp | -0.016 |

**noc (symulacja)**

| crop | rank-1 (czytelne) | rank-1 (wszystkie) | czytelne | AUC weryf. | TAR@FAR1% | accuracy (próg app) | Δ rank-1 | Δ AUC |
|---|---|---|---|---|---|---|---|---|
| yolo26s | 31.6 ± 10.1% | 1.1 ± 0.3% | 3.9 ± 0.0% | 0.708 ± 0.047 | 7.5 ± 6.8% | 68.3 ± 4.9% | +8.2 pp | +0.062 |
| yolo26m-night | 26.5 ± 1.1% | 15.6 ± 1.1% | 60.2 ± 0.0% | 0.650 ± 0.004 | 4.4 ± 0.8% | 66.2 ± 1.9% | +3.0 pp | +0.004 |
| yolov8n-night | 25.9 ± 4.2% | 9.1 ± 2.0% | 38.1 ± 0.0% | 0.668 ± 0.025 | 9.7 ± 3.1% | 68.2 ± 2.0% | +2.4 pp | +0.022 |
| yolov8m-night | 25.5 ± 1.0% | 13.3 ± 1.0% | 54.3 ± 0.0% | 0.635 ± 0.008 | 5.1 ± 1.6% | 66.8 ± 2.2% | +2.0 pp | -0.012 |
| yolo26s-night | 25.5 ± 6.6% | 7.9 ± 0.5% | 34.1 ± 0.0% | 0.626 ± 0.043 | 8.5 ± 3.1% | 67.6 ± 6.1% | +2.0 pp | -0.020 |
| wzorcowy (GT) | 23.5 ± 1.8% | – | 98.5 ± 0.0% | 0.646 ± 0.005 | 7.2 ± 1.2% | 65.5 ± 0.4% | +0.0 pp | +0.000 |
| yolov8n | 18.9 ± 3.6% | 2.1 ± 0.7% | 11.0 ± 0.0% | 0.568 ± 0.013 | 5.8 ± 2.8% | 66.4 ± 6.6% | -4.6 pp | -0.078 |
| yolov8m | 17.1 ± 5.4% | 0.7 ± 0.3% | 3.3 ± 0.0% | 0.544 ± 0.082 | 5.8 ± 5.6% | 61.8 ± 10.6% | -6.4 pp | -0.102 |
| yolo26m | 10.9 ± 5.0% | 2.8 ± 1.4% | 27.0 ± 0.0% | 0.519 ± 0.049 | 1.9 ± 0.7% | 67.1 ± 2.2% | -12.6 pp | -0.127 |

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
