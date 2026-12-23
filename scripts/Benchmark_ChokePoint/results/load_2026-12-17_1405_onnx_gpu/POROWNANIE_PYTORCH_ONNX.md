# Test obciążenia: PyTorch vs ONNX na GPU

- Część 1 (PyTorch): `load_2026-12-17_1246` · część 2 (ONNX na GPU): `load_2026-12-17_1405_onnx_gpu`
- Te same nagrania, ustawienia, modele i losowania domowników. Wartości w komórkach: **PyTorch → ONNX** (średnie z przebiegów).
- „Maks. kamer” = największa zmierzona liczba kamer, przy której tempo na kamerę wynosi co najmniej 95% tempa przy 1 kamerze (osobno dla każdego silnika).

## yolo26m-night + SFace

**Dzień** — maks. kamer: 4 → 8

| Kamery | kl./s na kamerę | kl./s najwolniejszej kamery | analiza klatki z YOLO, średnia [ms] | analiza p95 [ms] | CPU [%] | GPU [%] | RAM procesu, maks. [MB] | zajęta pamięć całej karty, maks. [MB] | F1 alarmów [%] |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.1 → 9.0 | 9.1 → 9.0 | 25.8 → 12.3 | 38 → 14 | 10 → 7 | 9 → 8 | 2297 → 2835 | 2045 → 3033 | 78.0 → 81.0 |
| 2 | 9.0 → 9.0 | 9.0 → 9.0 | 35.5 → 14.9 | 56 → 17 | 12 → 9 | 14 → 13 | 2289 → 2831 | 2050 → 3038 | 80.0 → 78.0 |
| 4 | 9.0 → 9.0 | 9.0 → 9.0 | 47.2 → 28.4 | 110 → 40 | 20 → 15 | 24 → 22 | 2307 → 2840 | 2069 → 3069 | 80.7 → 81.9 |
| 8 | 6.3 → 9.0 | 5.6 → 9.0 | 154.4 → 54.2 | 241 → 78 | 29 → 24 | 31 → 40 | 2346 → 2862 | 2113 → 3062 | 76.6 → 84.5 |

**Noc (symulacja)** — maks. kamer: 4 → 8

| Kamery | kl./s na kamerę | kl./s najwolniejszej kamery | analiza klatki z YOLO, średnia [ms] | analiza p95 [ms] | CPU [%] | GPU [%] | RAM procesu, maks. [MB] | zajęta pamięć całej karty, maks. [MB] | F1 alarmów [%] |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.0 → 9.0 | 9.0 → 9.0 | 25.9 → 12.4 | 41 → 14 | 9 → 7 | 8 → 7 | 2324 → 2841 | 2111 → 3047 | 75.0 → 75.0 |
| 2 | 9.0 → 9.0 | 9.0 → 9.0 | 33.8 → 14.6 | 56 → 17 | 12 → 9 | 14 → 13 | 2327 → 2843 | 2111 → 3047 | 75.0 → 75.0 |
| 4 | 9.0 → 9.0 | 9.0 → 9.0 | 44.5 → 26.3 | 106 → 38 | 18 → 13 | 24 → 22 | 2333 → 2850 | 2110 → 3047 | 75.0 → 75.0 |
| 8 | 6.4 → 9.0 | 5.7 → 9.0 | 151.8 → 59.3 | 238 → 80 | 22 → 21 | 31 → 40 | 2358 → 2863 | 2120 → 3047 | 69.9 → 75.0 |

![yolo26m-night + SFace](charts/P1_pytorch_vs_onnx_gpu.png)

## Jak czytać

- **PyTorch**: wersja z aplikacji. YOLO działa na karcie, a SFace przez OpenCV na procesorze.
- **ONNX GPU**: wszystkie operacje YOLO i SFace działają na karcie (CUDA), bez przejścia na procesor. Odczyt klatek, detekcja ruchu, skalowanie obrazu i wycinanie twarzy nadal wykonuje procesor.
- Przy małej liczbie kamer tempo w obu wersjach ogranicza limit aplikacji, więc porównuj też czas analizy i obciążenie.
- CPU, GPU i pamięć karty dotyczą całego komputera, więc inne otwarte programy i notatniki też je zwiększają.
- Oba silniki YOLO dostają obraz w tym samym rozmiarze. Małe różnice F1 mogą wynikać z tego, że pod obciążeniem analizowane są inne klatki.
