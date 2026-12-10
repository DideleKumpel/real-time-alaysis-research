# Podsumowanie czatu: detektory jedno- i dwufazowe na przykładzie modeli z projektu Guardian

## 1. Temat i cel
Czat służył do wyjaśnienia różnicy między detektorami obiektów jednofazowymi (one-stage) i dwufazowymi (two-stage). Przykładami były modele wytrenowane w repozytorium projektu Guardian / real-time-analysis-research.

## 2. Co zostało zrobione
- **W kodzie nic nie zmieniono.** Był to tylko przegląd repozytorium i wyjaśnienie.
- Przejrzane pliki i katalogi:
  - `models/YOLO/` zawiera 8 wytrenowanych modeli: `yolov8n_V1_S10000_E100_IMG640`, `yolov8m_V1_S10000_E150_IMG800`, `yolov10s_V1_S10000_E100_IMG640`, `yolov10m_V1_S10000_E150_IMG800`, `yolo11s_V1_S10000_E150_IMG640`, `yolo11m_V1_S10000_E150_IMG800`, `yolo26s_V1_S10000_E150_IMG640`, `yolo26m_V1_S10000_E150_IMG800`.
  - `models/YOLO/comperason/tabela_zbiorcza.txt` i `.csv` to zbiorcza tabela porównawcza YOLO.
  - `scripts/MobileNetSSD/MobileNet_Training_Blackwell.ipynb` to trening SSDLite320 z MobileNetV3. Model nazywa się `mobilenet_v3_ssdlite_V2_S10000_E80_IMG320_B32`.
  - `scripts/YOLO/YOLO_Training_Blackwell.ipynb` to trening modeli YOLO.
  - `models/YOLO/yolov10s_.../args.yaml` zawiera m.in. `nms: false` i `end2end: null`.
- Stwierdzono, że **wszystkie wytrenowane modele są jednofazowe**. W repozytorium nie ma żadnego detektora dwufazowego, np. Faster R-CNN.

## 3. Kluczowe decyzje projektowe i uzasadnienie
- Projekt używa wyłącznie detektorów jednofazowych. Uzasadnienie podane w rozmowie: system ma działać w czasie rzeczywistym na CPU stacji Guardian.Desktop, a detektory dwufazowe są na to zbyt wolne. Claude zaproponował to jako argumentację do pracy. Rozmowa nie potwierdziła, że to była pierwotna motywacja autora.
- Faster R-CNN został omówiony jako alternatywa teoretyczna. Nie był trenowany ani mierzony.

### Omówienie teoretyczne z rozmowy
- **Dwufazowy (Faster R-CNN):**
  - Faza 1: backbone (np. ResNet-50) tworzy mapę cech. RPN (Region Proposal Network) ocenia anchory pod kątem „obiekt czy tło” i zwraca ok. 300–2000 propozycji (RoI).
  - Faza 2: RoI Pooling lub RoI Align wycina cechy każdej propozycji. Głowica przypisuje klasę i doprecyzowuje ramkę.
  - Zalety: wyższa dokładność lokalizacji, lepsze wykrywanie małych i zasłoniętych obiektów.
  - Wada: niska szybkość, na CPU typowo pojedyncze FPS.
- **Jednofazowy (YOLO, SSD):** jedno przejście sieci i gęsta predykcja ramek oraz klas na kilku skalach mapy cech.
  - YOLOv8 i YOLO11 są anchor-free.
  - YOLOv10 i YOLO26 są dodatkowo NMS-free (end-to-end, przypisanie one-to-one w treningu).
  - SSD jest anchor-based (default boxes, klasa `__background__`).

## 4. Wyniki
Liczby pochodzą z `models/YOLO/comperason/tabela_zbiorcza.txt`. Klasy to „Person” i „Human head”.

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | FPS CPU | FPS GPU | ms CPU | Rozmiar [MB] |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv8m | 0.7782 | 0.6252 | 0.8706 | 0.7131 | 0.7840 | 14.3 | 97.9 | 69.9 | 52.1 |
| YOLOv11m | 0.7761 | 0.6185 | 0.8644 | 0.7166 | 0.7836 | 13.4 | 82.7 | 74.6 | 40.6 |
| YOLO26m | 0.7759 | 0.6264 | 0.8689 | 0.7142 | 0.7840 | 12.7 | 100.8 | 78.7 | 44.1 |
| YOLOv10m | 0.7712 | 0.6208 | 0.8668 | 0.6993 | 0.7741 | 14.7 | 96.7 | 68.0 | 33.5 |
| YOLO26s | 0.7536 | 0.5729 | 0.8521 | 0.6894 | 0.7622 | 28.6 | 106.5 | 35.0 | 20.3 |
| YOLOv11s | 0.7472 | 0.5627 | 0.8372 | 0.6861 | 0.7542 | 25.2 | 99.9 | 39.7 | 19.2 |
| YOLOv10s | 0.7252 | 0.5345 | 0.7989 | 0.6640 | 0.7252 | 27.9 | 106.8 | 35.8 | 16.6 |
| YOLOv8n | 0.6247 | 0.4083 | 0.6743 | 0.5801 | 0.6237 | 53.0 | 113.3 | 18.9 | 6.3 |

- **SSDLite320 + MobileNetV3** (z notebooka): mAP@0.5 = 0.3108, mAP@0.5:0.95 = 0.3108, 71.26 FPS na CPU, 137.25 FPS na GPU.
- **Wnioski:**
  - W rodzinie YOLO wyraźnie widać kompromis między dokładnością a szybkością. Najdokładniejszy jest YOLOv8m (mAP@0.5 0.778, 14.3 FPS na CPU), a najszybszy YOLOv8n (53 FPS na CPU, mAP@0.5 0.625).
  - YOLO26s wypada jako dobry kompromis: mAP@0.5 0.754 przy 28.6 FPS na CPU.
  - SSDLite jest najszybszy, ale ma wyraźnie najniższą dokładność.

## 5. Technologie, modele, zbiory danych
- **Modele:** YOLOv8 (n, m), YOLOv10 (s, m), YOLO11 (s, m), YOLO26 (s, m), SSDLite320 MobileNetV3 Large (`ssdlite320_mobilenet_v3_large` z torchvision, z wagami wstępnie wytrenowanymi na COCO).
- **Biblioteki:** Ultralytics (pliki `args.yaml`) i PyTorch/torchvision. Wersje: brak danych.
- **Dane:** klasy `Person` i `Human head`, dane wyeksportowane do formatu COCO JSON przez FiftyOne (funkcja `export_coco_json` w notebooku SSD). Nazwy modeli sugerują ok. 10 000 próbek (S10000) i 80–150 epok (E80–E150). Nazwa zbioru źródłowego: brak danych.
- **Jako alternatywa (nietrenowana):** Faster R-CNN (`fasterrcnn_resnet50_fpn`, `fasterrcnn_mobilenet_v3_large_fpn` z torchvision).

## 6. Problemy i ograniczenia
- W notebooku SSD mAP@0.5 i mAP@0.5:0.95 mają identyczną wartość (0.3108). To prawie na pewno błąd w liczeniu lub wypisywaniu metryki. **Problem nie został rozwiązany.**
- Brak modelu dwufazowego oznacza, że porównania one-stage z two-stage nie da się poprzeć własnymi pomiarami.

## 7. Co jest niedokończone lub otwarte
- Sprawdzenie i poprawienie metryki mAP@0.5:0.95 dla SSDLite.
- Opcjonalnie: wytrenowanie Faster R-CNN w istniejącym pipeline'ie COCO z notebooka SSD i dopisanie go do tabeli porównawczej.

## 8. Źródła i literatura
W rozmowie nie padły żadne artykuły ani linki. Do pracy przydałyby się oryginalne publikacje o Faster R-CNN, SSD, YOLO, MobileNetV3 i YOLOv10, ale trzeba je znaleźć osobno.

## 9. Rozdziały pracy, które mogą z tego skorzystać
- **Przegląd literatury / podstawy teoretyczne:** podział detektorów na jedno- i dwufazowe, RPN i RoI Align, anchor-based vs anchor-free, NMS vs NMS-free.
- **Wybór technologii / architektura:** uzasadnienie wyboru detektorów jednofazowych.
- **Testy i wyniki:** tabela porównawcza YOLO i SSDLite.
- **Wnioski:** kompromis dokładność/szybkość, kierunki dalszych prac (Faster R-CNN).

---

### a) Wybrane parametry i konfiguracje
- O ostatecznym wyborze modelu do systemu w tej rozmowie nie decydowano: brak danych.
- Konfiguracje wynikające z nazw modeli: warianty „s” trenowano na obrazach 640 px, warianty „m” na 800 px, YOLOv8n na 640 px, SSDLite na 320 px z batchem 32.
- YOLOv10s ma w `args.yaml` ustawione `nms: false` i `end2end: null`.
- Progi detekcji: brak danych.

### b) Sprzęt i warunki pomiarów
- FPS mierzono osobno na CPU i GPU. Konkretnych modeli procesora i karty nie ustalono: brak danych. Nazwy notebooków („Blackwell”) sugerują GPU z architektury NVIDIA Blackwell, ale w rozmowie tego nie potwierdzono.
- Rozdzielczości wejścia: 320, 640 lub 800 px, zależnie od modelu. Rozmiar batcha przy pomiarze: brak danych.

### c) Rysunki i tabele warte umieszczenia w pracy
- **Tabela:** zbiorcze porównanie modeli z punktu 4, z dopisanym wierszem SSDLite.
- **Diagram (do narysowania):** schemat porównawczy detektorów. Dla dwufazowego: backbone, RPN z propozycjami RoI, RoI Align, głowica klasyfikacji i regresji. Dla jednofazowego: backbone, neck (FPN/PAN), gęsta głowica, NMS albo jego brak.
- **Wykres (do przygotowania):** mAP@0.5 w funkcji FPS na CPU dla wszystkich modeli. Wykres frontu Pareto dobrze pokaże kompromis.
- **Tabela teoretyczna:** różnice jedno- i dwufazowe (przebieg, szybkość, dokładność, postprocessing).

### d) Mocne i słabe strony
- **Mocne:**
  - Wszystkie modele działają w czasie rzeczywistym na GPU (~83–137 FPS).
  - Lekkie warianty (YOLOv8n, YOLO26s, SSDLite) są użyteczne także na CPU.
  - YOLOv10 i YOLO26 nie potrzebują NMS, co skraca postprocessing.
  - Szeroko przetestowano 9 modeli.
- **Słabe:**
  - Brak detektora dwufazowego do porównania.
  - Na CPU modele „m” osiągają tylko ok. 13–15 FPS.
  - SSDLite ma niską dokładność, a jego metryka mAP@0.5:0.95 jest podejrzana.
  - Nie udokumentowano sprzętu użytego do pomiarów.
