# Benchmark czasowy: wersje bazowe vs ONNX

Sprzęt: Windows-10-10.0.26300-SP0 · AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD · 12 wątków CPU · GPU: NVIDIA GeForce RTX 5070 Ti

| Komponent | Model | Silnik | Urządzenie | ms (średnia ± odch.) | p95 ms | sam model ms | przyspieszenie vs baza | zgodność wyników |
|---|---|---|---|---|---|---|---|---|
| DeepFace | SFace | ONNX | GPU | 1.6 ± 0.1 | 4.7 | 1.5 | ×12.23 | cos 1.00000 |
| DeepFace | SFace | ONNX | CPU | 5.0 ± 0.1 | 5.6 | 4.7 | ×4.03 | cos 1.00000 |
| DeepFace | SFace | OpenCV DNN | CPU | 20.0 ± 0.3 | 21.5 | 19.8 | ×1.00 | cos 1.00000 |
| YOLO | yolo26m | ONNX | GPU | 11.7 ± 0.0 | 13.6 | 9.3 | ×1.67 | 99.6% ramek, IoU 0.991 |
| YOLO | yolo26m | PyTorch .pt | GPU | 19.5 ± 3.1 | 37.1 | 17.0 | ×1.00 | 100.0% ramek, IoU 1.000 |
| YOLO | yolo26m | ONNX | CPU | 152.2 ± 0.7 | 159.8 | 149.2 | ×0.13 | 99.6% ramek, IoU 0.991 |
| YOLO | yolo26m | PyTorch .pt | CPU | 159.0 ± 30.5 | 215.1 | 155.6 | ×0.12 | 100.0% ramek, IoU 1.000 |
| YOLO | yolo26m-night | ONNX | GPU | 15.7 ± 0.4 | 17.2 | 12.8 | ×1.10 | 99.8% ramek, IoU 0.989 |
| YOLO | yolo26m-night | PyTorch .pt | GPU | 17.2 ± 2.4 | 21.9 | 14.8 | ×1.00 | 100.0% ramek, IoU 1.000 |
| YOLO | yolo26m-night | PyTorch .pt | CPU | 156.5 ± 0.5 | 178.9 | 154.1 | ×0.11 | 100.0% ramek, IoU 1.000 |
| YOLO | yolo26m-night | ONNX | CPU | 169.1 ± 10.4 | 206.9 | 165.3 | ×0.10 | 99.8% ramek, IoU 0.989 |
| YOLO | yolo26s | ONNX | GPU | 9.6 ± 0.5 | 12.8 | 7.0 | ×1.36 | 99.3% ramek, IoU 0.844 |
| YOLO | yolo26s | PyTorch .pt | GPU | 13.1 ± 1.2 | 18.1 | 11.4 | ×1.00 | 100.0% ramek, IoU 1.000 |
| YOLO | yolo26s | ONNX | CPU | 40.2 ± 1.3 | 49.4 | 36.8 | ×0.33 | 99.3% ramek, IoU 0.844 |
| YOLO | yolo26s | PyTorch .pt | CPU | 52.7 ± 7.1 | 79.1 | 51.2 | ×0.25 | 100.0% ramek, IoU 1.000 |
| YOLO | yolo26s-night | ONNX | GPU | 10.4 ± 0.1 | 13.9 | 7.7 | ×1.31 | 99.8% ramek, IoU 0.867 |
| YOLO | yolo26s-night | PyTorch .pt | GPU | 13.5 ± 2.0 | 16.5 | 11.7 | ×1.00 | 100.0% ramek, IoU 1.000 |
| YOLO | yolo26s-night | ONNX | CPU | 35.2 ± 0.3 | 37.7 | 32.3 | ×0.38 | 99.8% ramek, IoU 0.867 |
| YOLO | yolo26s-night | PyTorch .pt | CPU | 41.7 ± 1.9 | 50.7 | 40.3 | ×0.32 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8m | PyTorch .pt | GPU | 11.3 ± 1.1 | 12.9 | 8.6 | ×1.00 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8m | ONNX | GPU | 13.1 ± 0.3 | 14.8 | 9.1 | ×0.86 | 99.6% ramek, IoU 0.983 |
| YOLO | yolov8m | PyTorch .pt | CPU | 133.6 ± 5.1 | 154.3 | 127.9 | ×0.08 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8m | ONNX | CPU | 171.0 ± 3.0 | 193.9 | 166.7 | ×0.07 | 99.6% ramek, IoU 0.983 |
| YOLO | yolov8m-night | ONNX | GPU | 14.9 ± 0.2 | 17.0 | 10.7 | ×1.04 | 99.8% ramek, IoU 0.986 |
| YOLO | yolov8m-night | PyTorch .pt | GPU | 15.6 ± 0.5 | 18.8 | 11.6 | ×1.00 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8m-night | PyTorch .pt | CPU | 138.0 ± 2.3 | 157.6 | 135.4 | ×0.11 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8m-night | ONNX | CPU | 168.2 ± 1.1 | 183.6 | 164.3 | ×0.09 | 99.8% ramek, IoU 0.986 |
| YOLO | yolov8n | ONNX | GPU | 7.0 ± 0.2 | 9.9 | 4.0 | ×1.42 | 99.4% ramek, IoU 0.879 |
| YOLO | yolov8n | PyTorch .pt | GPU | 9.9 ± 1.5 | 14.6 | 7.3 | ×1.00 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8n | PyTorch .pt | CPU | 18.7 ± 0.6 | 22.2 | 17.0 | ×0.53 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8n | ONNX | CPU | 18.8 ± 0.1 | 22.4 | 15.1 | ×0.53 | 99.4% ramek, IoU 0.879 |
| YOLO | yolov8n-night | ONNX | GPU | 8.3 ± 0.2 | 12.0 | 4.9 | ×1.26 | 97.6% ramek, IoU 0.882 |
| YOLO | yolov8n-night | PyTorch .pt | GPU | 10.5 ± 1.0 | 13.8 | 7.2 | ×1.00 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8n-night | PyTorch .pt | CPU | 18.7 ± 1.2 | 22.7 | 17.0 | ×0.56 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8n-night | ONNX | CPU | 19.1 ± 1.0 | 23.0 | 15.5 | ×0.55 | 97.6% ramek, IoU 0.882 |

## Cały pipeline (szacunek: YOLO + 1.1 twarzy/kl. × embedding)

| YOLO | Model twarzy | wersja jak w aplikacji: FPS (kamer przy 10 kl./s) | najszybsza wersja | FPS (kamer) |
|---|---|---|---|---|
| yolov8n | SFace | 31.7 (3) | ONNX cuda + ONNX cuda | 113.8 (11) |
| yolov8n-night | SFace | 31.1 (3) | ONNX cuda + ONNX cuda | 99.0 (9) |
| yolo26s | SFace | 28.8 (2) | ONNX cuda + ONNX cuda | 87.6 (8) |
| yolo26s-night | SFace | 28.5 (2) | ONNX cuda + ONNX cuda | 82.5 (8) |
| yolov8m | SFace | 30.4 (3) | PyTorch .pt cuda + ONNX cuda | 76.7 (7) |
| yolo26m | SFace | 24.3 (2) | ONNX cuda + ONNX cuda | 74.2 (7) |
| yolov8m-night | SFace | 26.9 (2) | ONNX cuda + ONNX cuda | 60.0 (5) |
| yolo26m-night | SFace | 25.8 (2) | ONNX cuda + ONNX cuda | 57.3 (5) |

![YOLO](charts/O_yolo_ms.png)
![DeepFace](charts/O_deepface_ms.png)

- **Zgodność YOLO**: odsetek ramek z wersji bazowej, które mają odpowiednik w danej wersji (ta sama klasa, IoU ≥ 0,5). ONNX ma stały rozmiar wejścia (kwadrat), a .pt skaluje prostokątnie, więc drobne różnice ramek są normalne.
- **Zgodność modeli twarzy**: średnie podobieństwo kosinusowe embeddingu ONNX do embeddingu z wersji bazowej (SFace: OpenCV DNN, pozostałe: Keras; 1,0 = identyczne).
- **Wersja jak w aplikacji**: YOLO `.pt` na GPU + SFace przez OpenCV na CPU.
- **sam model** = czas samego `forward`; reszta to przygotowanie obrazu w DeepFace / ultralytics.