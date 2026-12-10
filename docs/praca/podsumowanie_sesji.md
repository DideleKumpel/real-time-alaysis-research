# Zbiorcze podsumowanie sesji Claude Code (stan na 28.11.2026)

Ten plik zbiera podsumowania 7 sesji z folderu `real-time-alaysis-research` i układa je według spisu treści pracy. Szczegóły są w plikach źródłowych w [`podsumowania_sesji/`](podsumowania_sesji/):

| Nr | Plik | Ostatnia aktywność | Temat |
|---|---|---|---|
| 01 | [01_benchmark_face_detection.md](podsumowania_sesji/01_benchmark_face_detection.md) | 27.11 | wybór modeli, notatniki benchmarku, SFace, fine-tuning YOLO na noc |
| 02 | [02_aplikacja_mobilna_przechowywanie.md](podsumowania_sesji/02_aplikacja_mobilna_przechowywanie.md) | 17.11 | dane w aplikacji mobilnej, migracja środowiska, porządki w repo |
| 03 | [03_raport_komponentow.md](podsumowania_sesji/03_raport_komponentow.md) | 16.11 | wersja .docx raportu komponentów ChokePoint |
| 04 | [04_wykrywanie_ruchu.md](podsumowania_sesji/04_wykrywanie_ruchu.md) | 16.11 | detekcja ruchu, progi, tracker zdarzeń, profile czułości |
| 05 | [05_dostep_stacji_rodziny.md](podsumowania_sesji/05_dostep_stacji_rodziny.md) | 16.11 | model rodzina–stacja, kontrola dostępu, synchronizacja |
| 06 | [06_detektory_jedno_dwuetapowe.md](podsumowania_sesji/06_detektory_jedno_dwuetapowe.md) | 16.11 | detektory jedno- i dwuetapowe, tabela 8 modeli YOLO + SSDLite |
| 07 | [07_sciezki_zdjec_twarzy.md](podsumowania_sesji/07_sciezki_zdjec_twarzy.md) | 16.11 | naprawa ścieżek w SQLite, `pi-heif` |

## 1. Sprzeczności między sesjami: obowiązuje stan najnowszy

Sesje z 16–17.11 opisują stan sprzed zmian z sesji 01 (do 27.11). W pracy trzeba używać stanu **aktualnego**:

| Temat | Stan wcześniejszy (sesje 02, 04) | Stan aktualny (sesja 01) |
|---|---|---|
| Model twarzy | Facenet512, wybór modelu w ustawieniach | **tylko SFace (128 wymiarów)**, wybór modelu usunięty |
| Próg twarzy (czułość 3) | 0,30 (Facenet512), 0,40 (Facenet) | **0,34 (SFace)**; poziomy 1–5: 0,408 / 0,374 / 0,34 / 0,323 / 0,306 |
| Model YOLO | `yolo26m_V1_S10000_E150_IMG800`, 8 modeli do wyboru | `yolo26m` domyślny, **4 modele** w aplikacji (yolo26m, yolov8m, yolo26s, yolov8n) + **osobny model nocny** przełączany automatycznie |
| Baza SQLite | v4, kolumna `model` w `face_embeddings` | **v5**, bez kolumny `model`, migracja v4→v5 |
| Testy Guardian.Desktop | 64 | **69** (API 94, APP.Core 33) |
| Sprzęt pomiarów | „brak danych” (sesje 04, 06) | Windows 11, CPU AMD (Family 26 Model 68), **GPU RTX 5070 Ti 16 GB** |

Do sprawdzenia: liczba zdjęć Person&Head. Sesja 01 podaje 8000 treningowych + 2842 walidacyjnych, a nazwy modeli sugerują S10000.

## 2. Materiał według rozdziałów pracy

### 2. Podstawy teoretyczne
- **2.1 Detekcja ruchu:** różnica klatek (`absdiff`), Gauss 7×7, próg 25, morfologia 3×3, klatka zmniejszona do 320 px (sesja 04).
- **2.3 Detektory jedno- i dwuetapowe:** Faster R-CNN (RPN, RoI Align), YOLO, SSD, anchor-based i anchor-free, NMS i NMS-free w YOLOv10/YOLO26 (sesja 06).
- **2.5–2.7:** odległość kosinusowa, FAR/TAR/EER, rank-1, NIST FRVT jako punkt odniesienia (FAR ≤ 0,1%) (sesja 04).

### 3. Przegląd istniejących rozwiązań
**Brak materiału w żadnej sesji.** Rozdział trzeba napisać od zera.

### 4. Projekt systemu
- **4.3 Architektura i przepływ:** ruch → YOLO → twarze → werdykt klatki (`IDLE`/`MOTION`/`KNOWN`/`UNKNOWN`/`NO_FACE`) → tracker zdarzeń → decyzja (sesja 04). Przełączanie dzień/noc (sesja 01). Stacja → API → aplikacja mobilna (sesja 05).
- **4.4 Przypadki użycia / role:** rodzina 1:N stacje, logowanie na stacji tylko dla członków jej rodziny, monitoring niezależny od zalogowanego użytkownika (sesja 05).
- **4.5 Baza serwera:** `Guardian.API/docs/database-design.md`, migracja EF `SingleFaceModel` (sesja 01).
- **4.6 Dane lokalne:** SQLite v5, pliki w `data/faces`, `data/recordings`, `data/thumbnails`, problem ze ścieżkami bezwzględnymi (sesje 01, 07).
- **4.7 API:** JWT, access token 15 min, refresh token, klucz urządzenia w keyringu, `RequireMemberAsync` → 403, podpisane URL-e plików (sesje 02, 05). Plan w `Guardian.API/docs/api-plan.md`.
- **4.8 Technologie:** Python 3.11.9, Ultralytics 8.4.21, DeepFace, OpenCV, customtkinter; .NET 10, EF Core 10, PostgreSQL 18, .NET MAUI (`net10.0-android`, min. API 26), FCM (sesje 01, 02).

### 5. Zbiory danych, fine-tuning i optymalizacja
- **5.1 Person&Head:** Open Images V7, klasy Person i Human head, eksport do COCO przez FiftyOne (sesje 01, 06).
- **5.2 Trening 8 modeli YOLO:** lista modeli i tabela `models/YOLO/comperason/tabela_zbiorcza.*` (sesja 06). SSDLite320 + MobileNetV3: mAP@0.5 = 0,3108, przy czym **mAP@0.5:0.95 ma identyczną wartość, co jest prawdopodobnie błędem** (sesja 06).
- **5.4 Porównanie detektorów:** zbiorcza tabela mAP / FPS CPU / FPS GPU (sesja 06). yolo11 i yolov10 odrzucone jako zdominowane (sesja 01).
- **5.5 Model twarzy:** wybór SFace i odrzucenie VGG-Face oraz Facenet512, z uzasadnieniem (sesja 01).
- **Fine-tuning na noc** (brak osobnego podrozdziału w spisie treści): symulacja `night.py` (domain randomization), konfiguracja treningu, wyniki yolo26m-night (sesja 01).
- **5.6 ONNX:** istnieje notatnik `NB05_ONNX.ipynb`. **Wyniki nie były omawiane w żadnej sesji.**

### 6. Implementacja
- **6.2.2 Potok analizy:** `ai/pipeline.py`, `ai/yolo_detector.py` (`is_night_frame`), `ai/face_matcher.py` (sesje 01, 04).
- **6.2.3 Tracker i czułość:** `IncidentEventTracker`, `known_override_ratio`, tabela 5 profili czułości po zmianie progów (8/5 na poziomie 3), `grace` 3 s, maks. 30 s zdarzenia, bufor 3 s (sesje 02, 04).
- **6.2.5 Offline i synchronizacja:** `UploadState` NEW → METADATA → VIDEO → DONE, 5 incydentów na rundę, migawka embeddingów przez `face_data_version` (sesje 01, 05).
- **6.3 API:** `EmbeddingValidator` (SFace, 128), `PairAsync`, `RequireMemberAsync`, `Infrastructure/Storage` (sesje 01, 02, 05).
- **6.4 Aplikacja mobilna:** refresh token w `SecureStorage` (Keystore), access token tylko w RAM, `Preferences`, brak lokalnej bazy (sesja 02). **O MVVM, odtwarzaniu wideo i „Mojej twarzy” brak materiału.**
- **6.5 Testy automatyczne:** 94 / 33 / 69 testów, migracja v4→v5 sprawdzona na kopii bazy (sesja 01).

### 7. Badania
- **7.2 Środowisko:** ChokePoint P1E/P2E, S1–S4, C1–C3, 800×600, 30 kl./s, analiza co 3. klatkę; sprzęt w sekcji 1; parametry symulacji nocy (sesja 01).
- **7.3 Detekcja osób:** recall głowy dzień/noc dla 4 modeli (sesja 01), F1 yolov8m 96,7% (sesja 03), krzywa F1 z maksimum 0,79 przy pewności 0,417 (sesja 04).
- **7.4 Rozpoznawanie twarzy:** tabela 6 modeli (rank-1, AUC, EER, TAR@FAR1%) (sesje 03, 04), TAR/FAR SFace przy 0,34 (sesja 01), próg DeepFace 0,593 dający ok. 95% FAR (sesje 01, 03).
- **7.5 Cały system:** wpływ wycinka YOLO na rank-1 (sesja 03). **Pełny benchmark systemu (NB02) z SFace i nowymi progami nie był uruchamiany.**
- **7.6 Oświetlenie:** wyniki dzień/noc, fine-tuning yolo26m-night, np. P1 noc 18% → 72% (sesja 01).
- **7.7 CPU vs GPU, ONNX:** FPS CPU/GPU z tabeli zbiorczej (sesja 06), czasy etapów z `estimate.json` (sesja 02). **Brak wyników ONNX.**
- **7.8 Test obciążenia 1/2/4/8 kamer:** istnieje `NB04_Test_obciazenia.ipynb`. **Wyniki nie były omawiane.**

### 8. Wnioski
Mocne i słabe strony są w sekcji „d” każdej sesji. Najważniejsze ograniczenia:
- noc tylko symulowana, bez testu na kamerze IR,
- rozpoznawanie twarzy w nocy TAR < 10%,
- progi dobrane na tych samych danych, na których są raportowane,
- brak śledzenia osób (luka „domownik, potem obcy”),
- progi liczone w klatkach, więc zależne od FPS,
- brak synchronizacji z API do stacji,
- brak detektora dwuetapowego do porównania.

## 3. Rysunki i tabele dostępne w repozytorium

- `models/YOLO/yolo26m-night_V1_S10842_E40_IMG800_B16/`: `results.png`, krzywe PR/F1/P/R, macierz pomyłek, batche, `porownanie_walidacja.csv`, `porownanie_chokepoint.csv`.
- `models/YOLO/comperason/`: `tabela_zbiorcza.csv`, `wykres_mAP_vs_FPS.png`, `wykres_radar.png`.
- `scripts/YOLO/runs/detect/yolo26m_V1_S10000_E150_IMG800_B16/BoxF1_curve.png` (uzasadnienie progu YOLO 0,45).
- `scripts/Benchmark_ChokePoint/results/komponenty_2026-11-16_2154/p1/`: `KOMPONENTY_RAPORT.md`/`.docx`, `charts/K1_modele_twarzy.png`, `K2_yolo.png`, `K3_wplyw_wyciecia.png`, `tables/face_summary.csv`.
- `scripts/DeepFace/runs/facenet_deepface/`: `roc_and_distances*.png`, `accuracy_vs_speed.png`.
- Benchmark oświetlenia i tłumu (`01_f1_warunki.png` i inne): wygenerowane, ale nie są w gicie.

Diagramy do narysowania: architektura API / Desktop / APP, potok analizy z przełączaniem dzień/noc, schemat blokowy decyzji trackera, sekwencja logowania na stacji, przepływ incydentu, przepływ tokenów w aplikacji mobilnej, schemat detektora jedno- i dwuetapowego.

## 4. Luki do uzupełnienia przed pisaniem

1. Rozdział 3 (przegląd rozwiązań): brak materiału.
2. Bibliografia: w żadnej sesji nie padły artykuły. Trzeba dobrać źródła: YOLO, YOLOv10, SSD, MobileNetV3, Faster R-CNN, FaceNet, SFace, ArcFace, VGG-Face, ChokePoint, Open Images, DeepFace, ByteTrack, NIST FRVT.
3. Wyniki ONNX (NB05) i testu obciążenia (NB04): nieomówione, nie wiadomo, czy policzone.
4. Pełny benchmark systemu (NB02) z SFace i nowymi progami: nieuruchomiony.
5. yolov8m-night: wytrenowany i ustawiony jako model nocny, ale nieoceniony. W repozytorium są już też (niezacommitowane) foldery `yolo26s-night_V1_S10842_E40_IMG640_B32` i `yolov8n-night_V1_S10842_E40_IMG640_B16`, więc fine-tuning yolo26s i yolov8n został uruchomiony po zakończeniu sesji 01. Wyników nikt jeszcze nie omawiał.
6. Metryka mAP@0.5:0.95 dla SSDLite: prawdopodobnie błędna.
7. Aplikacja mobilna (MVVM, wideo, „Moja twarz”): brak opisu w sesjach.
8. Uzasadnienie progów klatkowych 8/5: tylko jakościowe („system był zbyt czuły”), bez pomiaru.
