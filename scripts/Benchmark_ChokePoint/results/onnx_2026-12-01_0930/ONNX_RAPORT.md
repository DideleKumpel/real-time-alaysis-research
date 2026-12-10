# Benchmark czasowy: wersje bazowe vs ONNX

Sprzęt: Windows-10-10.0.26200-SP0 · AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD · 12 wątków CPU · GPU: NVIDIA GeForce RTX 5070 Ti

| Komponent | Model | Silnik | Urządzenie | ms (średnia ± odch.) | p95 ms | sam model ms | przyspieszenie vs baza | zgodność wyników |
|---|---|---|---|---|---|---|---|---|
| DeepFace | Facenet | ONNX | CPU | 4.9 ± 0.1 | 5.3 | 4.6 | ×16.97 | cos 1.00000 |
| DeepFace | Facenet | ONNX | GPU | 5.9 ± 0.5 | 7.1 | 5.8 | ×14.01 | cos 1.00000 |
| DeepFace | Facenet | TensorFlow/Keras | CPU | 83.1 ± 1.9 | 94.9 | 82.9 | ×1.00 | cos 1.00000 |
| DeepFace | Facenet512 | ONNX | CPU | 4.9 ± 0.0 | 5.1 | 4.6 | ×16.73 | cos 1.00000 |
| DeepFace | Facenet512 | ONNX | GPU | 5.7 ± 0.2 | 6.2 | 5.5 | ×14.36 | cos 1.00000 |
| DeepFace | Facenet512 | TensorFlow/Keras | CPU | 81.9 ± 1.7 | 87.1 | 81.7 | ×1.00 | cos 1.00000 |
| YOLO | yolo26m | PyTorch .pt | GPU | 10.1 ± 0.2 | 11.2 | 8.4 | ×1.00 | 100.0% ramek, IoU 1.000 |
| YOLO | yolo26m | ONNX | GPU | 10.9 ± 0.3 | 11.9 | 8.8 | ×0.92 | 96.3% ramek, IoU 0.992 |
| YOLO | yolo26m | PyTorch .pt | CPU | 128.8 ± 1.5 | 139.9 | 126.9 | ×0.08 | 100.0% ramek, IoU 1.000 |
| YOLO | yolo26m | ONNX | CPU | 156.7 ± 4.7 | 179.0 | 153.3 | ×0.06 | 96.3% ramek, IoU 0.992 |
| YOLO | yolo26m-night | ONNX | GPU | 10.7 ± 0.2 | 12.3 | 8.8 | ×1.05 | 97.0% ramek, IoU 0.987 |
| YOLO | yolo26m-night | PyTorch .pt | GPU | 11.2 ± 1.7 | 13.1 | 9.8 | ×1.00 | 100.0% ramek, IoU 1.000 |
| YOLO | yolo26m-night | PyTorch .pt | CPU | 124.7 ± 1.3 | 132.8 | 123.0 | ×0.09 | 100.0% ramek, IoU 1.000 |
| YOLO | yolo26m-night | ONNX | CPU | 142.2 ± 1.1 | 152.7 | 139.3 | ×0.08 | 97.0% ramek, IoU 0.987 |
| YOLO | yolo26s | ONNX | GPU | 7.0 ± 0.3 | 10.0 | 5.2 | ×1.41 | 98.4% ramek, IoU 0.894 |
| YOLO | yolo26s | PyTorch .pt | GPU | 9.9 ± 1.8 | 11.9 | 8.7 | ×1.00 | 100.0% ramek, IoU 1.000 |
| YOLO | yolo26s | ONNX | CPU | 32.0 ± 0.5 | 35.4 | 29.3 | ×0.31 | 98.4% ramek, IoU 0.894 |
| YOLO | yolo26s | PyTorch .pt | CPU | 33.9 ± 1.1 | 36.8 | 32.6 | ×0.29 | 100.0% ramek, IoU 1.000 |
| YOLO | yolo26s-night | ONNX | GPU | 6.8 ± 0.1 | 7.0 | 5.0 | ×1.79 | 98.9% ramek, IoU 0.915 |
| YOLO | yolo26s-night | PyTorch .pt | GPU | 12.2 ± 0.6 | 13.4 | 10.8 | ×1.00 | 100.0% ramek, IoU 1.000 |
| YOLO | yolo26s-night | PyTorch .pt | CPU | 32.9 ± 0.1 | 34.2 | 31.7 | ×0.37 | 100.0% ramek, IoU 1.000 |
| YOLO | yolo26s-night | ONNX | CPU | 33.1 ± 1.1 | 39.4 | 30.3 | ×0.37 | 98.9% ramek, IoU 0.915 |
| YOLO | yolov8m | ONNX | GPU | 10.8 ± 0.1 | 12.2 | 8.1 | ×1.03 | 98.1% ramek, IoU 0.989 |
| YOLO | yolov8m | PyTorch .pt | GPU | 11.1 ± 1.2 | 12.8 | 8.4 | ×1.00 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8m | PyTorch .pt | CPU | 134.6 ± 5.4 | 152.4 | 129.0 | ×0.08 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8m | ONNX | CPU | 159.9 ± 5.3 | 172.8 | 156.2 | ×0.07 | 98.1% ramek, IoU 0.989 |
| YOLO | yolov8m-night | PyTorch .pt | GPU | 9.8 ± 1.3 | 10.7 | 7.4 | ×1.00 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8m-night | ONNX | GPU | 10.2 ± 0.1 | 11.2 | 7.7 | ×0.96 | 98.6% ramek, IoU 0.988 |
| YOLO | yolov8m-night | PyTorch .pt | CPU | 119.4 ± 0.8 | 127.0 | 116.6 | ×0.08 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8m-night | ONNX | CPU | 153.5 ± 0.7 | 161.3 | 150.3 | ×0.06 | 98.6% ramek, IoU 0.988 |
| YOLO | yolov8n | ONNX | GPU | 5.9 ± 0.2 | 9.6 | 3.4 | ×1.23 | 96.1% ramek, IoU 0.927 |
| YOLO | yolov8n | PyTorch .pt | GPU | 7.2 ± 1.2 | 8.7 | 5.3 | ×1.00 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8n | PyTorch .pt | CPU | 15.1 ± 0.2 | 16.0 | 13.6 | ×0.48 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8n | ONNX | CPU | 15.8 ± 0.9 | 19.4 | 12.7 | ×0.46 | 96.1% ramek, IoU 0.927 |
| YOLO | yolov8n-night | ONNX | GPU | 5.7 ± 0.3 | 7.4 | 3.3 | ×1.28 | 96.4% ramek, IoU 0.940 |
| YOLO | yolov8n-night | PyTorch .pt | GPU | 7.3 ± 1.2 | 8.8 | 5.3 | ×1.00 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8n-night | PyTorch .pt | CPU | 15.2 ± 0.4 | 16.6 | 13.6 | ×0.48 | 100.0% ramek, IoU 1.000 |
| YOLO | yolov8n-night | ONNX | CPU | 15.3 ± 0.5 | 17.2 | 12.6 | ×0.48 | 96.4% ramek, IoU 0.940 |

## Cały pipeline (szacunek: YOLO + 1.1 twarzy/kl. × embedding)

| YOLO | Model twarzy | wersja jak w aplikacji: FPS (kamer przy 10 kl./s) | najszybsza wersja | FPS (kamer) |
|---|---|---|---|---|
| yolov8n-night | Facenet512 | 10.4 (1) | ONNX cuda + ONNX cpu | 91.2 (9) |
| yolov8n-night | Facenet | 10.3 (1) | ONNX cuda + ONNX cpu | 91.2 (9) |
| yolov8n | Facenet512 | 10.5 (1) | ONNX cuda + ONNX cpu | 89.6 (8) |
| yolov8n | Facenet | 10.3 (1) | ONNX cuda + ONNX cpu | 89.6 (8) |
| yolo26s-night | Facenet512 | 9.9 (0) | ONNX cuda + ONNX cpu | 82.8 (8) |
| yolo26s-night | Facenet | 9.8 (0) | ONNX cuda + ONNX cpu | 82.8 (8) |
| yolo26s | Facenet512 | 10.2 (1) | ONNX cuda + ONNX cpu | 81.5 (8) |
| yolo26s | Facenet | 10.0 (1) | ONNX cuda + ONNX cpu | 81.4 (8) |
| yolov8m-night | Facenet512 | 10.2 (1) | PyTorch .pt cuda + ONNX cpu | 66.5 (6) |
| yolov8m-night | Facenet | 10.0 (1) | PyTorch .pt cuda + ONNX cpu | 66.4 (6) |
| yolo26m | Facenet512 | 10.1 (1) | PyTorch .pt cuda + ONNX cpu | 65.1 (6) |
| yolo26m | Facenet | 10.0 (1) | PyTorch .pt cuda + ONNX cpu | 65.0 (6) |
| yolo26m-night | Facenet512 | 10.0 (1) | ONNX cuda + ONNX cpu | 62.5 (6) |
| yolo26m-night | Facenet | 9.9 (0) | ONNX cuda + ONNX cpu | 62.5 (6) |
| yolov8m | Facenet512 | 10.0 (1) | ONNX cuda + ONNX cpu | 62.1 (6) |
| yolov8m | Facenet | 9.9 (0) | ONNX cuda + ONNX cpu | 62.1 (6) |

![YOLO](charts/O_yolo_ms.png)
![DeepFace](charts/O_deepface_ms.png)

- **Zgodność YOLO**: odsetek ramek z wersji bazowej, które mają odpowiednik w danej wersji (ta sama klasa, IoU ≥ 0,5). ONNX ma stały rozmiar wejścia (kwadrat), a .pt skaluje prostokątnie, więc drobne różnice ramek są normalne.
- **Zgodność DeepFace**: średnie podobieństwo kosinusowe embeddingu ONNX do embeddingu z Keras (1,0 = identyczne).
- **sam model** = czas samego `forward`; reszta to przygotowanie obrazu w DeepFace / ultralytics.