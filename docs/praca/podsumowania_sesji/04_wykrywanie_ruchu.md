# Podsumowanie sesji 04: Guardian.Desktop, progi detekcji i zgłaszania incydentów

## 1. Temat i cel
Analiza, jak aplikacja desktopowa Guardian wykrywa ruch, osoby i obce twarze oraz przy jakich progach zdarzenie staje się incydentem. Celem była ocena progów (YOLO, odległość kosinusowa, liczba klatek) i zmniejszenie liczby fałszywych alarmów.

## 2. Co zostało zrobione
- Przeanalizowany kod (bez zmian):
  - `Guardian.Desktop/ai/motion_detector.py`: detekcja ruchu,
  - `Guardian.Desktop/ai/pipeline.py`: kolejność ruch → YOLO → twarze → werdykt,
  - `Guardian.Desktop/ai/types.py`: werdykty klatki, przypisanie głów do sylwetek,
  - `Guardian.Desktop/ai/face_matcher.py`: odległość kosinusowa,
  - `Guardian.Desktop/app/services/event_tracker.py`: `IncidentEventTracker`, decyzja o incydencie,
  - `Guardian.Desktop/app/config/sensitivity.py`: profile czułości 1–5,
  - `Guardian.Desktop/app/config/settings.py`: stałe.
- Przeanalizowane wyniki:
  - `scripts/Benchmark_ChokePoint/results/komponenty_2026-11-16_2154/p1/tables/face_summary.csv` i `face_runs.csv`,
  - `scripts/DeepFace/runs/facenet_deepface/results_summary.csv`,
  - `scripts/YOLO/runs/detect/yolo26m_V1_S10000_E150_IMG800_B16/BoxF1_curve.png`.
- **Zmiana w kodzie:** podniesione progi liczby klatek potrzebnych do incydentu:
  - `app/config/sensitivity.py`: wszystkie 5 profili,
  - `app/services/monitoring_service.py` (`MonitoringConfig`) i `app/services/event_tracker.py`: domyślne wartości dopasowane do poziomu 3 (8 klatek „bez twarzy” / 5 klatek „obca twarz”).
- Testy: `python -m pytest tests` w `Guardian.Desktop`, wynik **64 passed**. Zmiana nie jest zacommitowana.

## 3. Kluczowe decyzje projektowe i uzasadnienie
- **Ruch jako tani filtr wstępny.** YOLO działa tylko przy ruchu, przez 3 s po nim i dopóki w kadrze jest osoba. Oszczędza to moc obliczeniową. Sam ruch bez osoby nigdy nie tworzy incydentu.
- **Decyzja na poziomie zdarzenia, nie pojedynczej klatki.** Rozpoznawanie twarzy myli się na pojedynczych klatkach, więc incydent wymaga minimalnej liczby podejrzanych klatek.
- **Reguła `known_override_ratio`.** Zdarzenie jest ignorowane, gdy wszystkie osoby rozpoznano choć raz jako domowników i `klatki_domownik ≥ r × klatki_obcy`. Kompensuje błędne uznanie domownika za obcego (kąt, jakość kamery).
- **Podniesienie progów klatkowych** (decyzja użytkownika: system był zbyt czuły). Wcześniej na poziomie 3 wystarczały 2 klatki z obcą twarzą (~0,2 s przy 10 FPS).
- **Odrzucona alternatywa: procent klatek całego zdarzenia.**
  - Krótkie zdarzenie z jedną błędną klatką daje 100%, więc alarm.
  - W długim zdarzeniu z domownikiem obcy się rozmywa.
- **Zaproponowana (niewdrożona) alternatywa:**
  - próg w sekundach zamiast w klatkach (niezależny od FPS),
  - okno przesuwne „k z n” (np. ≥60% podejrzanych klatek w ostatnich ~2 s),
  - minimalny łączny czas obecności,
  - opcjonalnie śledzenie ID osób (ByteTrack w Ultralytics).

## 4. Wyniki, metryki, wnioski

**YOLO** (model `yolo26m_V1_S10000_E150_IMG800_B16`, krzywa F1-confidence ze zbioru walidacyjnego):
- maksimum F1 (wszystkie klasy) to **0,79 przy pewności 0,417**,
- krzywa jest prawie płaska w zakresie ~0,2–0,7,
- klasa „Human head” osiąga F1 ok. 0,85, klasa „Person” ok. 0,72,
- wniosek: próg aplikacji 0,45 leży praktycznie w optimum.

**Rozpoznawanie twarzy, benchmark ChokePoint (`face_summary.csv`), dzień:**

| Model | Rank-1 | AUC | EER | TAR@FAR1% | FAR przy progu aplikacji | Najlepszy próg | Czas embeddingu |
|---|---|---|---|---|---|---|---|
| SFace | 0,949 | 0,954 | 0,121 | 0,675 | 0,95 | 0,33 | ~18,8 ms/twarz |
| VGG-Face | 0,913 | 0,982 | 0,069 | 0,816 | 0,85 | 0,45 | ~47,6 ms/twarz |
| **Facenet512** | 0,853 | 0,961 | 0,100 | 0,638 | **0,161** | **0,273** | ~84,4 ms/twarz |
| GhostFaceNet | 0,773 | 0,884 | 0,195 | 0,487 | 0,955 | 0,39 | ~92,5 ms/twarz |
| ArcFace | 0,719 | 0,622 | 0,440 | 0,048 | 1,0 | – | ~54,8 ms/twarz |
| Facenet | 0,619 | 0,723 | 0,354 | 0,031 | **0,969** | ~0,017 | ~85,0 ms/twarz |

- Facenet512 przy progu 0,30:
  - balanced accuracy 78,8% wobec 79,0% przy najlepszym progu,
  - TAR ok. 74–75%, misidentyfikacja ok. 11%,
  - średnia odległość: ta sama osoba ok. 0,21–0,22, obca osoba ok. 0,66–0,68.
- W nocy wszystkie modele wyraźnie słabną. Facenet512: AUC 0,551, EER 0,463, rank-1 0,138, czyli prawie losowo.

**Ewaluacja DeepFace (`results_summary.csv`, inny zbiór, 500 par pozytywnych i 500 negatywnych):**

| Konfiguracja | Accuracy | AUC | FAR | FRR | Szybkość |
|---|---|---|---|---|---|
| Facenet512, cosine, retinaface | 0,793 | 0,996 | 0,002 | 0,412 | ~1,3 FPS |
| Facenet512, cosine, skip | 0,665 | 0,970 | 0,0 | 0,67 | ~5,9 FPS |
| Facenet, cosine, retinaface | 0,89 | – | 0,01 | 0,21 | – |
| Facenet, cosine, skip | – | – | 0,358 | 0,364 | – |
| ArcFace, cosine, retinaface | 0,949 | 0,974 | – | – | – |
| ArcFace, cosine, skip | – | – | 0,99 | – | – |

**Wnioski:**
- Próg 0,30 dla Facenet512 jest bliski optimum, ale tolerancyjny: około 16% FAR na pojedynczą klatkę. Łagodzi to logika wieloklatkowa.
- Próg 0,40 dla Facenet nie pasuje do danych ChokePoint (FAR ok. 97%).

## 5. Technologie, modele, zbiory danych
- Python, OpenCV (`absdiff`, `GaussianBlur`, `threshold`, `morphologyEx`), NumPy.
- Ultralytics YOLO: własny model `yolo26m_V1_S10000_E150_IMG800` z klasami „Person” i „Human head”. Wersje bibliotek: brak danych.
- DeepFace: Facenet512 (domyślny, 512 wymiarów) i Facenet (128 wymiarów); w benchmarku także SFace, VGG-Face, GhostFaceNet, ArcFace. Detektory w ewaluacji DeepFace: retinaface oraz skip.
- Zbiór ChokePoint (warunki dzień i noc). Zbiór użyty w ewaluacji DeepFace: brak danych.
- pytest.

## 6. Problemy i ograniczenia
- **Zbyt czułe progi klatkowe:** 2 klatki z obcą twarzą wystarczały do alarmu. Rozwiązanie: podniesione progi (pkt a).
- **Brak śledzenia osób między klatkami.** Liczone są klatki, nie osoby. Luka: domownik sam, potem obcy sam w tym samym zdarzeniu (przerwa < 3 s) daje `max_subjects = max_known = 1`. Reguła override może wtedy zignorować obcego, np. 10 klatek domownika wobec 5 klatek obcego. **Nierozwiązane.**
- **Progi zależą od FPS analizy.** Na wolniejszym sprzęcie 8 klatek to dłuższy czas, więc szybkie przejście przez kadr może nie wywołać alarmu. **Nierozwiązane.**
- **Przy kilku osobach jedna klatka podbija oba liczniki** (domownik i obcy), więc przeliczenie `known_override_ratio` na procent jest przybliżone.
- **Facenet (128) z progiem 0,40 jest praktycznie bezużyteczny** w tej konfiguracji (wycinki z YOLO bez wyrównania twarzy). **Nierozwiązane.**
- **Słaba skuteczność w nocy.** Wybór progu nic nie zmienia.

## 7. Niedokończone i otwarte
- Implementacja progu czasowego lub okna przesuwnego zamiast progu klatkowego (zaproponowane, bez decyzji).
- Śledzenie ID osób (ByteTrack) i test scenariusza „domownik, potem obcy”.
- Korekta progu dla Facenet albo usunięcie tego modelu z wyboru.
- Ponowne uruchomienie benchmarku zdarzeń ChokePoint z nowymi progami klatkowymi.
- Commit zmian.
- Nieskomentowana zmiana w `Guardian.Desktop/data/camera_registry.json`, niewprowadzona w tym czacie.

## 8. Źródła i literatura
- Dokumentacja i domyślne progi DeepFace: Facenet512 cosine 0,30, Facenet cosine 0,40.
- Ultralytics YOLO: domyślna pewność predykcji 0,25, tryb `model.track(..., tracker="bytetrack.yaml")`.
- NIST FRVT: wspomniany jako punkt odniesienia (systemy produkcyjne pracują przy FAR ≤ 0,1%).
- ByteTrack i SORT: wspomniane jako algorytmy śledzenia.
- Konkretne artykuły i linki: brak danych (nie padły w rozmowie).

## 9. Rozdziały pracy, które mogą z tego skorzystać
- **Przegląd literatury:** frame differencing, YOLO, embeddingi twarzy i odległość kosinusowa, metryki biometryczne (FAR, TAR, EER), głosowanie w czasie, śledzenie obiektów.
- **Architektura:** ścieżka ruch → YOLO → twarze → werdykt → tracker zdarzeń.
- **Implementacja:** algorytm detekcji ruchu, reguły decyzyjne trackera, profile czułości.
- **Testy i wyniki:** krzywa F1 YOLO, tabela modeli twarzy z ChokePoint, ewaluacja DeepFace.
- **Wnioski:** kompromis FAR/FRR, ograniczenia (noc, brak śledzenia, zależność od FPS), dalsze prace.

---

## a) Ostatecznie wybrane parametry

**Detekcja ruchu** (stałe w `settings.py` i `motion_detector.py`):
- zmniejszenie klatki do szerokości 320 px,
- rozmycie Gaussa 7×7,
- próg różnicy jasności piksela **25** (skala 0–255),
- otwarcie i domknięcie morfologiczne jądrem 3×3.

**Pozostałe stałe:**
- podtrzymanie YOLO po ustaniu ruchu: **3 s**,
- analiza: maksymalnie **10 FPS**,
- minimalny rozmiar twarzy: **60 px**,
- koniec zdarzenia po **3 s** bez osób albo po **30 s** trwania,
- bufor nagrania sprzed zdarzenia: **3 s**.

**Profile czułości (po zmianie):**

| Poziom | Ruch (% kadru) | Pewność YOLO | Mnożnik progu twarzy | Klatki „bez twarzy” | Klatki „obca twarz” | known_override_ratio |
|---|---|---|---|---|---|---|
| 1 | 0,6% | 0,60 | 1,20 | 20 (było 8) | 12 (było 5) | 0,25 |
| 2 | 0,4% | 0,50 | 1,10 | 12 (było 5) | 8 (było 3) | 0,5 |
| **3 (domyślny)** | 0,2% | 0,45 | 1,00 | **8** (było 3) | **5** (było 2) | 1,0 |
| 4 | 0,15% | 0,40 | 0,95 | 5 (było 2) | 3 (było 2) | 2,0 |
| 5 | 0,1% | 0,35 | 0,90 | 3 (było 1) | 2 (było 1) | wyłączone |

**Próg odległości kosinusowej:** próg bazowy razy mnożnik z profilu. Bazowo **0,30 dla Facenet512** (domyślny model) i **0,40 dla Facenet**; Facenet512 na poziomie 3 ma więc 0,30.

**Uzasadnienie:**
- pewność YOLO: maksimum F1 na walidacji (0,417),
- próg twarzy: domyślna wartość DeepFace, potwierdzona benchmarkiem (najlepszy próg 0,273 ± 0,025),
- progi klatkowe: ograniczenie fałszywych alarmów. Na poziomie 3 to ~0,8 s / ~0,5 s obecności przy 10 FPS.

## b) Sprzęt i warunki pomiarów
- CPU/GPU, rozdzielczość wideo w benchmarku: **brak danych** (nie sprawdzano w rozmowie).
- Znane warunki:
  - ChokePoint w podziale na dzień i noc,
  - konfiguracja przechwytywania w aplikacji 1280×720,
  - limit analizy 10 FPS,
  - w ewaluacji DeepFace podane czasy (~170–765 ms na parę) i FPS (1,3–8,4).

## c) Rysunki, tabele i zrzuty warte umieszczenia w pracy
- **`scripts/YOLO/runs/detect/yolo26m_V1_S10000_E150_IMG800_B16/BoxF1_curve.png`:** krzywa F1 od pewności dla klas Person i Human head, maksimum 0,79 przy 0,417. Uzasadnia wybór progu YOLO.
- W tym samym folderze są też `BoxPR_curve.png`, `confusion_matrix_normalized.png` i `results.png`. Zawartości nie oglądano.
- **`scripts/DeepFace/runs/facenet_deepface/roc_and_distances.png`, `roc_and_distances_by_model.png`, `accuracy_vs_speed.png`:** krzywe ROC i rozkłady odległości. Istnieją, zawartości nie oglądano.
- **Tabela modeli twarzy z `face_summary.csv`** (rank-1, AUC, EER, TAR@FAR1%, FAR przy progu aplikacji, najlepszy próg, czas embeddingu; dzień i noc).
- **Tabela profili czułości** (pkt a).
- **Diagram do narysowania:** ścieżka ruch → YOLO → rozpoznanie twarzy → werdykt klatki (`IDLE`, `MOTION`, `KNOWN`, `UNKNOWN`, `NO_FACE`) → tracker zdarzenia → decyzja (obca osoba, osoba bez twarzy, ignoruj).
- **Diagram reguł decyzyjnych `_decide_reason`** jako schemat blokowy.

## d) Mocne i słabe strony

**Mocne:**
- Tani filtr ruchu ogranicza uruchamianie YOLO.
- Próg ruchu względny do kadru, więc niezależny od rozdzielczości kamery.
- Próg YOLO i próg twarzy uzasadnione empirycznie (F1, benchmark).
- Decyzja wieloklatkowa i reguła override ograniczają fałszywe alarmy.
- 5 konfigurowalnych poziomów czułości.
- Osobny stan dla każdej kamery.
- Pokrycie testami (64 testy).

**Słabe:**
- Brak śledzenia osób, z luką „domownik, potem obcy”.
- Progi liczone w klatkach, więc zależne od wydajności sprzętu.
- Wysoki FAR rozpoznawania na pojedynczą klatkę (~16% dla Facenet512).
- Prawie losowe rozpoznawanie w nocy.
- Nieużyteczna konfiguracja Facenet (128) z progiem 0,40.
- Wycinki twarzy bez wyrównania (w DeepFace detektor retinaface wyraźnie poprawiał wyniki, ale był kilka razy wolniejszy).
