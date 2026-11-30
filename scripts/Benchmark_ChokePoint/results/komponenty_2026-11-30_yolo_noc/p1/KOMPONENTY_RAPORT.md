# Statystyki komponentów — Portal 1 — wnętrze, sztuczne oświetlenie

Ramka wzorcowa: szer. 2.94×, wys. 4.26× rozstawu oczu, środek -0.35× poniżej oczu (kalibracja na desktop/yolo26m, n = 292). Próbek testowych: 900, osób w galerii-kandydatach: 25, przebiegi: 3 (różne losowania domowników). Rejestracja zawsze w dzień.

## 2. Samo YOLO (bez modelu twarzy)

**dzień**

| yolo | precyzja głowy | recall głowy | F1 głowy | recall osoby | czytelne (≥ min px) | fałsz. głowy/kl. | fałsz. na pustej kl. | IoU z ramką wzorc. | przesunięcie oczu | ms/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov8m | 98.6% | 94.8% | 96.7% | 10.0% | 93.6% | 0.013 | 0.000 | 0.681 | 0.191 | 10 |
| yolov8m-night | 98.0% | 94.2% | 96.1% | 5.2% | 92.1% | 0.019 | 0.022 | 0.685 | 0.192 | 10 |
| yolo26m-night | 98.6% | 87.6% | 92.8% | 8.4% | 87.1% | 0.012 | 0.000 | 0.688 | 0.191 | 12 |
| yolo26s-night | 99.3% | 84.8% | 91.5% | 4.6% | 84.6% | 0.006 | 0.000 | 0.692 | 0.184 | 10 |
| yolo26m | 85.5% | 95.8% | 90.4% | 21.8% | 94.2% | 0.162 | 0.200 | 0.684 | 0.194 | 12 |
| yolo26s | 98.3% | 82.8% | 89.9% | 11.2% | 82.8% | 0.014 | 0.000 | 0.698 | 0.182 | 10 |
| yolov8n-night | 99.6% | 75.3% | 85.8% | 8.4% | 75.3% | 0.003 | 0.033 | 0.691 | 0.183 | 7.729 |
| yolov8n | 99.7% | 73.4% | 84.6% | 9.2% | 73.4% | 0.002 | 0.000 | 0.686 | 0.182 | 7.694 |

**noc (symulacja)**

| yolo | precyzja głowy | recall głowy | F1 głowy | recall osoby | czytelne (≥ min px) | fałsz. głowy/kl. | fałsz. na pustej kl. | IoU z ramką wzorc. | przesunięcie oczu | ms/kl. |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov8m-night | 97.4% | 78.0% | 86.6% | 11.3% | 77.6% | 0.021 | 0.156 | 0.665 | 0.199 | 11 |
| yolo26m-night | 95.4% | 72.0% | 82.1% | 13.2% | 71.7% | 0.034 | 0.200 | 0.673 | 0.200 | 13 |
| yolo26s-night | 98.6% | 70.0% | 81.9% | 5.4% | 70.0% | 0.010 | 0.178 | 0.677 | 0.187 | 20 |
| yolov8n-night | 99.8% | 60.0% | 74.9% | 9.8% | 60.0% | 0.001 | 0.022 | 0.683 | 0.182 | 10 |
| yolo26m | 99.4% | 18.0% | 30.5% | 32.8% | 18.0% | 0.001 | 0.033 | 0.581 | 0.203 | 13 |
| yolov8m | 100.0% | 9.6% | 17.4% | 5.2% | 9.6% | 0.000 | 0.000 | 0.650 | 0.204 | 11 |
| yolov8n | 100.0% | 6.1% | 11.5% | 27.7% | 6.1% | 0.000 | 0.022 | 0.662 | 0.171 | 9.680 |
| yolo26s | 100.0% | 1.6% | 3.1% | 22.2% | 1.6% | 0.000 | 0.000 | 0.673 | 0.159 | 21 |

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
