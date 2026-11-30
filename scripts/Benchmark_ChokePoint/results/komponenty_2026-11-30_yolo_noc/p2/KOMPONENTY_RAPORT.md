# Statystyki komponentów — Portal 2 — wnętrze ze światłem z zewnątrz (zmienne oświetlenie)

Ramka wzorcowa: szer. 3.05×, wys. 4.19× rozstawu oczu, środek -0.21× poniżej oczu (kalibracja na desktop/yolo26m, n = 259). Próbek testowych: 1038, osób w galerii-kandydatach: 29, przebiegi: 3 (różne losowania domowników). Rejestracja zawsze w dzień.

## 2. Samo YOLO (bez modelu twarzy)

**dzień**

| yolo | precyzja głowy | recall głowy | F1 głowy | recall osoby | czytelne (≥ min px) | fałsz. głowy/kl. | fałsz. na pustej kl. | IoU z ramką wzorc. | przesunięcie oczu | ms/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo26m | 93.7% | 82.3% | 87.6% | 22.7% | 80.8% | 0.055 | 0.000 | 0.742 | 0.140 | 12 |
| yolo26m-night | 96.8% | 75.2% | 84.7% | 12.1% | 74.0% | 0.025 | 0.000 | 0.743 | 0.144 | 12 |
| yolov8m-night | 95.0% | 75.2% | 84.0% | 6.2% | 73.7% | 0.039 | 0.000 | 0.737 | 0.144 | 10 |
| yolov8m | 95.2% | 71.4% | 81.6% | 9.6% | 70.4% | 0.036 | 0.000 | 0.729 | 0.147 | 10 |
| yolov8n-night | 99.7% | 64.8% | 78.6% | 4.4% | 64.2% | 0.002 | 0.000 | 0.748 | 0.140 | 7.667 |
| yolov8n | 99.5% | 57.5% | 72.9% | 4.2% | 56.6% | 0.003 | 0.000 | 0.747 | 0.144 | 7.723 |
| yolo26s-night | 94.5% | 54.8% | 69.4% | 33.2% | 54.8% | 0.032 | 0.000 | 0.729 | 0.147 | 11 |
| yolo26s | 98.2% | 51.8% | 67.8% | 30.7% | 51.6% | 0.010 | 0.000 | 0.730 | 0.140 | 10 |

**noc (symulacja)**

| yolo | precyzja głowy | recall głowy | F1 głowy | recall osoby | czytelne (≥ min px) | fałsz. głowy/kl. | fałsz. na pustej kl. | IoU z ramką wzorc. | przesunięcie oczu | ms/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo26m-night | 100.0% | 60.6% | 75.5% | 33.5% | 60.2% | 0.000 | 0.006 | 0.723 | 0.149 | 13 |
| yolov8m-night | 98.5% | 55.2% | 70.7% | 19.7% | 54.3% | 0.009 | 0.050 | 0.712 | 0.159 | 11 |
| yolov8n-night | 100.0% | 38.1% | 55.1% | 11.8% | 38.1% | 0.000 | 0.000 | 0.728 | 0.159 | 13 |
| yolo26s-night | 96.5% | 34.1% | 50.4% | 41.5% | 34.1% | 0.013 | 0.028 | 0.717 | 0.159 | 18 |
| yolo26m | 97.9% | 27.4% | 42.8% | 83.6% | 27.0% | 0.006 | 0.117 | 0.673 | 0.175 | 13 |
| yolov8n | 98.3% | 11.0% | 19.8% | 70.9% | 11.0% | 0.002 | 0.022 | 0.694 | 0.196 | 10 |
| yolo26s | 97.6% | 3.9% | 7.6% | 63.0% | 3.9% | 0.001 | 0.000 | 0.720 | 0.164 | 21 |
| yolov8m | 97.2% | 3.4% | 6.5% | 43.7% | 3.3% | 0.001 | 0.000 | 0.654 | 0.196 | 11 |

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
