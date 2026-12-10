# Test obciążenia: PyTorch vs ONNX na GPU

- Część 1 (PyTorch): `load_2026-12-01_0851` · część 2 (ONNX na GPU): `load_2026-12-01_1114_onnx_gpu`
- Te same nagrania, ustawienia, modele i losowania domowników. Wartości w komórkach: **PyTorch → ONNX** (średnie z przebiegów).
- „Maks. kamer” = największa zmierzona liczba kamer, przy której tempo na kamerę wynosi co najmniej 95% tempa przy 1 kamerze (osobno dla każdego silnika).

## desktop/yolo26m + SFace

**Dzień** — maks. kamer: 4 → 8

| Kamery | kl./s na kamerę | kl./s najwolniejszej kamery | analiza klatki z YOLO, średnia [ms] | analiza p95 [ms] | CPU [%] | GPU [%] | RAM procesu, maks. [MB] | zajęta pamięć całej karty, maks. [MB] | F1 alarmów [%] |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.0 → 9.0 | 9.0 → 9.0 | 24.0 → 12.9 | 32 → 15 | 9 → 11 | 8 → 9 | 2311 → 2654 | 2953 → 6006 | 84.9 → 83.3 |
| 2 | 9.0 → 9.0 | 9.0 → 9.0 | 30.8 → 15.5 | 50 → 18 | 11 → 12 | 14 → 14 | 2302 → 2649 | 2957 → 6001 | 81.5 → 81.8 |
| 4 | 9.0 → 9.0 | 9.0 → 9.0 | 40.3 → 24.8 | 96 → 37 | 19 → 16 | 24 → 23 | 2320 → 2657 | 3120 → 6002 | 83.1 → 83.6 |
| 8 | 6.6 → 9.0 | 6.0 → 9.0 | 141.7 → 54.9 | 233 → 85 | 25 → 27 | 33 → 41 | 2358 → 2678 | 3092 → 6025 | 76.8 → 86.2 |

**Noc (symulacja)** — maks. kamer: 4 → 8

| Kamery | kl./s na kamerę | kl./s najwolniejszej kamery | analiza klatki z YOLO, średnia [ms] | analiza p95 [ms] | CPU [%] | GPU [%] | RAM procesu, maks. [MB] | zajęta pamięć całej karty, maks. [MB] | F1 alarmów [%] |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.0 → 9.0 | 9.0 → 9.0 | 21.9 → 12.9 | 32 → 15 | 8 → 8 | 8 → 8 | 2338 → 2658 | 3089 → 5977 | 75.6 → 72.8 |
| 2 | 9.0 → 9.0 | 9.0 → 9.0 | 27.3 → 17.3 | 51 → 21 | 11 → 10 | 15 → 14 | 2341 → 2661 | 3115 → 5970 | 75.3 → 73.9 |
| 4 | 9.0 → 9.0 | 9.0 → 9.0 | 32.5 → 25.4 | 75 → 36 | 17 → 14 | 25 → 22 | 2347 → 2666 | 3074 → 5973 | 75.4 → 75.4 |
| 8 | 7.1 → 9.0 | 6.6 → 9.0 | 124.7 → 49.2 | 228 → 80 | 23 → 24 | 37 → 41 | 2371 → 2681 | 3074 → 6024 | 65.4 → 74.1 |

![desktop/yolo26m + SFace](charts/P1_pytorch_vs_onnx_gpu.png)

## Jak czytać

- **PyTorch**: wersja z aplikacji. YOLO działa na karcie, a SFace przez OpenCV na procesorze.
- **ONNX GPU**: wszystkie operacje YOLO i SFace działają na karcie (CUDA), bez przejścia na procesor. Odczyt klatek, detekcja ruchu, skalowanie obrazu i wycinanie twarzy nadal wykonuje procesor.
- Przy małej liczbie kamer tempo w obu wersjach ogranicza limit aplikacji, więc porównuj też czas analizy i obciążenie.
- CPU, GPU i pamięć karty dotyczą całego komputera, więc inne otwarte programy i notatniki też je zwiększają.
- Oba silniki YOLO dostają obraz w tym samym rozmiarze. Małe różnice F1 mogą wynikać z tego, że pod obciążeniem analizowane są inne klatki.
