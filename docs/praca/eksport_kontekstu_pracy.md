# Eksport kontekstu pracy inżynierskiej: system Guardian

Dokument do wklejenia w nowy czat, który ma pomóc w pisaniu pracy. Zebrany 28.11.2026 z 13 sesji Claude Code:
- 7 sesji roboczych z folderu repozytorium,
- 6 sesji wykonawczych uruchomionych przez koordynatora projektu „Praca inżynierska” na claude.ai.

Dodatkowe źródła: stan repozytorium `real-time-alaysis-research` oraz dokumenty wydziału (wymagania i szablon WEAiI).

Oznaczenia: **[brak w sesjach]** znaczy, że informacji nie ma w żadnej sesji ani w repozytorium i trzeba ją uzupełnić. Liczby podano tak, jak zapisano je w sesjach i plikach wyników.

---

## 1. Metryka i wymagania formalne

- **Uczelnia:** Politechnika Opolska, Wydział Elektrotechniki, Automatyki i Informatyki (WEAiI). Praca dyplomowa inżynierska.
- **Autor:** Dawid Mackiewicz.
- **Tytuł, promotor, kierunek, nr albumu, terminy, wymagana objętość:** [brak w sesjach].
- **Wymagania wydziału dla pracy inżynierskiej:**
  - rozpoznanie literaturowe problemu i jego aktualnego stanu,
  - rozwiązanie zadania inżynierskiego,
  - użycie współczesnych narzędzi,
  - elementy badawcze powiązane z praktyką,
  - najważniejszym wynikiem mają być praktyczne, inżynierskie wnioski,
  - informacja o wykorzystanej literaturze i o użytych nieoryginalnych kodach źródłowych,
  - **wyodrębniona specyfikacja oryginalnego wkładu autora** w podsumowaniu,
  - przy pracy, której efektem jest program: **opis algorytmu, specyfikacja funkcji i krótki opis ich przeznaczenia** (stąd Dodatek A).
- **Szablon WEAiI:**
  - Struktura i wymiary stron:
    - kolejność: strona tytułowa, spis treści, wprowadzenie, cel i zakres pracy, rozdziały teoretyczne i praktyczne, podsumowanie, bibliografia, załączniki,
    - **rozdział 1 to „Wprowadzenie”** (tło i gruntowny przegląd literatury, od 3–4 do kilkunastu stron), **rozdział 2 to „Cel i zakres pracy”**, ostatni to „Podsumowanie” (ok. 2–3 strony, bez rysunków i tabel, z zaletami, ograniczeniami, wkładem własnym i kierunkami rozwoju),
    - A4, czcionka 12 pkt, podpisy 11 pkt, interlinia 1,5, margines lewy 3,5 cm, pozostałe 2,5 cm.
  - Numeracja:
    - numeracja do 3 poziomów, **bez pojedynczych podrozdziałów** (4.1 ma sens tylko, gdy jest 4.2),
    - rysunki „Rys. X.Y.” z podpisem pod spodem, tabele „Tab. X.Y.” z podpisem nad, wzory (X.Y) przy prawym marginesie; bez kropki po podpisach i tytułach,
    - każdy rysunek, tabela i pozycja bibliografii musi mieć odwołanie w tekście; nie wolno pisać „powyżej” ani „poniżej”, tylko „rys. 3.1”.
  - Język i typografia:
    - forma bezosobowa („przetestowano”), pełne zdania, bez stylu pretensjonalnego,
    - akronim rozwinięty przy pierwszym użyciu, np. „GDM (ang. gradient descent with momentum)”,
    - rozdział ani podrozdział nie zaczyna się ani nie kończy rysunkiem, tabelą lub wzorem,
    - półpauza (–) jako myślnik, twarde spacje po jednoliterowych spójnikach,
    - nazwy programów kursywą, kod czcionką Courier.
  - Cytowanie:
    - numeryczne w nawiasach kwadratowych po spacji: [1], [2, 3, 5],
    - bibliografia sortowana alfabetycznie po nazwiskach,
    - szablon mówi o „kilku do kilkunastu” pozycjach i zaleca źródła recenzowane, a nie Wikipedię ani chatboty.

## 2. Spis treści (wersja użytkownika) i uwagi zgodności z szablonem

```
1. Wstęp (1.1 Cel pracy, 1.2 Zakres pracy)
2. Podstawy teoretyczne
   2.1 Detekcja ruchu w obrazie (różnica klatek, Background Subtraction)
   2.2 Sieci konwolucyjne w skrócie
   2.3 Detekcja obiektów: detektory dwuetapowe i jednoetapowe
   2.4 YOLO i MobileNet SSD
   2.5 Rozpoznawanie twarzy: detekcja, embeddingi, funkcje straty
   2.6 Weryfikacja a identyfikacja, osoba nieznana
   2.7 Metryki: mAP, FAR/FRR, ROC, FPS
3. Przegląd istniejących rozwiązań
   3.1 Komercyjne kamery i systemy z rozpoznawaniem twarzy
   3.2 Rozwiązania open source
   3.3 Przetwarzanie lokalne a chmurowe
4. Projekt systemu
   4.1 Wymagania funkcjonalne, 4.2 Wymagania niefunkcjonalne
   4.3 Architektura i przepływ danych
   4.4 Przypadki użycia: administrator, domownik, stacja
   4.5 Projekt bazy danych serwera (PostgreSQL, ERD)
   4.6 Projekt danych lokalnych (SQLite, JSON)
   4.7 Projekt API: zasoby, uwierzytelnianie, uprawnienia
   4.8 Dobór technologii
5. Zbiory danych: fine-tuning i optymalizacja
   5.1 Zbiór Person&Head, 5.2 Trening 8 modeli YOLO, [5.3 brak],
   5.4 Porównanie detektorów, 5.5 Wybór modelu twarzy i augmentacja,
   5.6 Eksport i optymalizacja w ONNX
6. Implementacja
   6.1 Środowisko, narzędzia i struktura repozytorium
   6.2 Aplikacja desktopowa (Python): 6.2.1 akwizycja i wiele kamer, 6.2.2 potok ruch–YOLO–DeepFace,
       6.2.3 tracker zdarzeń, czułość, decyzja o incydencie, 6.2.4 nagrywanie, 6.2.5 offline i synchronizacja, 6.2.6 UI
   6.3 API (ASP.NET Core): 6.3.1 uwierzytelnianie i bezpieczeństwo, 6.3.2 rodziny, stacje, kamery,
       6.3.3 profile twarzy i współdzielenie wektorów, 6.3.4 incydenty, pliki, push, e-maile
   6.4 Aplikacja mobilna (.NET MAUI): 6.4.1 MVVM, 6.4.2 zdarzenia i wideo, 6.4.3 „Moja twarz”, 6.4.4 rodzina, profil, powiadomienia
   6.5 Testy automatyczne
7. Badania
   [7.1 brak], 7.2 Środowisko: sprzęt, ChokePoint, protokół, symulacja nocy, 7.3 Detekcja osób,
   7.4 Rozpoznawanie twarzy, 7.5 Cały system (detektor × model twarzy), 7.6 Oświetlenie i rozdzielczość,
   7.7 CPU vs GPU, bazowe vs ONNX, 7.8 Test obciążenia 1/2/4/8 kamer
8. Podsumowanie i wnioski
   8.1 Realizacja celu, [wyniki badań – bez numeru], 8.2 Wkład własny, 8.3 Ograniczenia, 8.4 Kierunki rozwoju
Bibliografia, Dodatek A (opis algorytmu i specyfikacja funkcji), Dodatek B (kod programu)
```

**Niezgodności z szablonem do rozstrzygnięcia:**
1. Szablon wymaga „1. Wprowadzenie” i „2. Cel i zakres pracy” jako osobnych rozdziałów, a spis ma „1. Wstęp” z 1.1 i 1.2. Propozycja: rozdzielić i przenumerować resztę.
2. Luki w numeracji (5.3, 7.1) i nienumerowany punkt w rozdziale 8. Propozycja:
   - 5.3: fine-tuning YOLO na noc, bo ten materiał istnieje, a nie ma swojego podrozdziału,
   - 7.1: cel i plan badań,
   - „wyniki badań” jako 8.2.
3. Podsumowanie według szablonu ma 2–3 strony i nie zawiera tabel.
4. Bibliografia: przy tym zakresie tematu realne jest 25–40 pozycji.

## 3. Opis systemu Guardian

System monitoringu domowego z lokalną analizą obrazu. Wykrywa osoby i rozpoznaje domowników po twarzy, a incydent zgłasza, gdy w kadrze jest osoba obca albo osoba bez widocznej twarzy.

**Komponenty (repozytorium `real-time-alaysis-research`):**
- **Guardian.Desktop** („stacja”):
  - Python 3.11.9, customtkinter, OpenCV, Ultralytics 8.4.21 (YOLO), DeepFace/TensorFlow, SQLite, `keyring`,
  - obsługuje wiele kamer i analizuje obraz lokalnie,
  - nagrywa incydenty i synchronizuje je z API.
- **Guardian.API:**
  - .NET 10, ASP.NET Core, EF Core 10, PostgreSQL 18,
  - JWT (access token 15 min + refresh token), klucz urządzenia dla stacji,
  - podpisane URL-e plików, push przez Firebase Cloud Messaging (FCM).
- **Guardian.APP:**
  - .NET MAUI (`net10.0-android`, min. API 26),
  - MVVM: widoki Login, Register, Incidents, IncidentDetails, MyFace, Members, Profile, ServerSettings i Startup; ViewModele Auth, Incidents, IncidentDetails, MyFace, Profile i ViewModelBase,
  - push przez FCM jest wyłączony, bo brakuje `google-services.json`.
- **Skrypty:**
  - `scripts/YOLO` (trening, fine-tuning na noc),
  - `scripts/MobileNetSSD`,
  - `scripts/DeepFace` (ewaluacja),
  - `scripts/Benchmark_ChokePoint` (benchmark, 6 notatników NB01–NB06),
  - `scripts/ProofOfCOncepts`.
- **Dokumentacja:** `Guardian.API/docs/api-plan.md`, `database-design.md`, `etap-1-2-instrukcja.md`, `etap-3-4-instrukcja.md`, `PODSUMOWANIE-PRAC.md`.

**Potok analizy na stacji:**
- Kolejne etapy:
  - detekcja ruchu (różnica klatek),
  - YOLO (klasy Person i Human head), przy klatkach nocnych automatycznie model nocny,
  - wycinek głowy i embedding SFace,
  - porównanie kosinusowe z galerią domowników,
  - werdykt klatki: `IDLE`, `MOTION`, `KNOWN`, `UNKNOWN` albo `NO_FACE`,
  - tracker zdarzeń i decyzja: obca osoba, osoba bez twarzy albo ignoruj.
- Detekcja ruchu:
  - klatka zmniejszona do 320 px, rozmycie Gaussa 7×7, `absdiff`, próg 25, morfologia 3×3,
  - YOLO działa tylko przy ruchu, przez 3 s po nim i dopóki w kadrze jest osoba,
  - sam ruch bez osoby nigdy nie tworzy incydentu.
- Analiza maks. 10 FPS, przechwytywanie 1280×720, minimalna twarz 60 px.
- Koniec zdarzenia po 3 s bez osób albo po 30 s trwania; bufor nagrania sprzed zdarzenia 3 s.
- Decyzja zapada na poziomie zdarzenia, nie pojedynczej klatki: potrzebna jest minimalna liczba podejrzanych klatek.
- Reguła `known_override_ratio`: zdarzenie jest ignorowane, gdy wszystkie osoby rozpoznano choć raz jako domowników i `klatki_domownik ≥ r × klatki_obcy`.

**Profile czułości (stan aktualny, commit `f5c7bbc`):**

| Poziom | Ruch (% kadru) | Pewność YOLO | Mnożnik progu twarzy | Próg SFace | Klatki „bez twarzy” | Klatki „obca twarz” | known_override_ratio |
|---|---|---|---|---|---|---|---|
| 1 | 0,6% | 0,60 | 1,20 | 0,408 | 20 | 12 | 0,25 |
| 2 | 0,4% | 0,50 | 1,10 | 0,374 | 12 | 8 | 0,5 |
| 3 (domyślny) | 0,2% | 0,45 | 1,00 | 0,34 | 8 | 5 | 1,0 |
| 4 | 0,15% | 0,40 | 0,95 | 0,323 | 5 | 3 | 2,0 |
| 5 | 0,1% | 0,35 | 0,90 | 0,306 | 3 | 2 | wyłączone |

Wcześniej progi klatek wynosiły 3/2 na poziomie 3. Podniesiono je, bo system był zbyt czuły. Uzasadnienie jest jakościowe, nie było osobnego pomiaru. Na poziomie 3 przy 10 FPS odpowiada to ok. 0,8 s / 0,5 s obecności.

**Model danych i dostęp:**
- Użytkownik należy do rodziny z rolą; rodzina ma 1:N stacji bez limitu (`PairAsync` sprawdza tylko rolę Admin).
- Stacja zna swoje `family_id` z parowania.
- Na stacji mogą się zalogować tylko członkowie jej rodziny (`adopt_session` sprawdza `/me`). API niezależnie wywołuje `RequireMemberAsync` i zwraca 403, więc kontrola dostępu ma dwie warstwy.
- Monitoring działa niezależnie od zalogowanego użytkownika, bo stacja uwierzytelnia się kluczem urządzenia przechowywanym w keyringu Windows.
- Synchronizacja incydentów idzie tylko ze stacji do API: `UploadState` NEW → METADATA → VIDEO → DONE, po 5 incydentów na rundę. API zbiera incydenty całej rodziny (`FamilyId`, `DeviceId`), a aplikacja mobilna widzi wszystkie (`GET /api/v1/incidents`, film przez podpisany URL).
- Embeddingi twarzy są współdzielone w rodzinie. Po zmianie `families.face_data_version` stacje pobierają pełną migawkę.
- Okno „online” stacji to 3 min od ostatniego heartbeatu.
- Aplikacja mobilna:
  - refresh token w `SecureStorage` (Android Keystore), access token tylko w RAM,
  - adres serwera i motyw w `Preferences`,
  - brak lokalnej bazy.
- SQLite na stacji jest w wersji v5:
  - `face_embeddings` bez kolumny `model`, unikalna para (`sample_id`, `variant`),
  - migracja v4→v5 robi kopię `.bak`.
  - Pliki leżą w `data/faces`, `data/recordings` i `data/thumbnails`. Ścieżki w bazie są bezwzględne, co psuje dane po przeniesieniu folderu (problem naprawiony ręcznie).

## 4. Zbiory danych i modele

- **Person&Head:** Open Images V7, klasy Person i Human head.
  - Sesja z 27.11 podaje 8000 zdjęć treningowych i 2842 walidacyjnych; nazwy modeli bazowych mają S10000, a nocnych S10842.
  - Eksport do COCO JSON przez FiftyOne (dla SSD).
- **8 modeli YOLO** (`models/YOLO/`): yolov8n (640), yolov8m (800), yolov10s (640), yolov10m (800), yolo11s (640), yolo11m (800), yolo26s (640), yolo26m (800); 100–150 epok.
- **SSDLite320 + MobileNetV3 Large:** z torchvision, wagi COCO, 80 epok, 320 px, batch 32.

**Porównanie detektorów** (`models/YOLO/comperason/tabela_zbiorcza.*`, zbiór walidacyjny Person&Head):

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | FPS CPU | FPS GPU | ms CPU | MB |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv8m | 0,7782 | 0,6252 | 0,8706 | 0,7131 | 0,7840 | 14,3 | 97,9 | 69,9 | 52,1 |
| YOLO11m | 0,7761 | 0,6185 | 0,8644 | 0,7166 | 0,7836 | 13,4 | 82,7 | 74,6 | 40,6 |
| YOLO26m | 0,7759 | 0,6264 | 0,8689 | 0,7142 | 0,7840 | 12,7 | 100,8 | 78,7 | 44,1 |
| YOLOv10m | 0,7712 | 0,6208 | 0,8668 | 0,6993 | 0,7741 | 14,7 | 96,7 | 68,0 | 33,5 |
| YOLO26s | 0,7536 | 0,5729 | 0,8521 | 0,6894 | 0,7622 | 28,6 | 106,5 | 35,0 | 20,3 |
| YOLO11s | 0,7472 | 0,5627 | 0,8372 | 0,6861 | 0,7542 | 25,2 | 99,9 | 39,7 | 19,2 |
| YOLOv10s | 0,7252 | 0,5345 | 0,7989 | 0,6640 | 0,7252 | 27,9 | 106,8 | 35,8 | 16,6 |
| YOLOv8n | 0,6247 | 0,4083 | 0,6743 | 0,5801 | 0,6237 | 53,0 | 113,3 | 18,9 | 6,3 |
| SSDLite320 MobileNetV3 | 0,3108 | 0,3108 (podejrzane, prawdopodobnie błąd) | – | – | – | 71,26 | 137,25 | – | – |

- yolo11 i yolov10 odrzucono jako zdominowane: gorsza jakość przy tej samej lub mniejszej szybkości.
- W aplikacji zostały 4 modele: yolo26m (domyślny), yolov8m, yolo26s, yolov8n.
- Wszystkie detektory są jednoetapowe. Uzasadnienie: praca w czasie rzeczywistym na CPU stacji. Faster R-CNN omówiono tylko teoretycznie, nie był trenowany. YOLOv10 i YOLO26 nie potrzebują NMS.
- Próg pewności YOLO 0,45 jest bliski maksimum F1 = 0,79 przy 0,417 (`BoxF1_curve.png` modelu yolo26m; Human head F1 ok. 0,85, Person ok. 0,72).

**Modele twarzy:** porównano SFace, VGG-Face, Facenet512, GhostFaceNet, ArcFace i Facenet (DeepFace). **Wybrano tylko SFace** (128 wymiarów, próg 0,34). Powody:
- najlepszy w nocy w obu scenariuszach, najlepszy lub drugi w dzień, najszybszy,
- VGG-Face odrzucony: w P2 przepuszczał 19% obcych przy progu 0,36, był ok. 2,5× wolniejszy i ma ok. 500 MB wag,
- Facenet512 odrzucony: w nocy przyjmował 77–91% obcych.

Wcześniej domyślny był Facenet512 z progiem 0,30. Wybór modelu w ustawieniach usunięto.

**Fine-tuning YOLO na noc (materiał na 5.3):**
- Dane: zdjęcia Person&Head plus ich nocne kopie 1:1 z `night.py`, z losowymi parametrami dla każdego zdjęcia (domain randomization); 85% kopii w trybie IR.
- Symulacja nocy (`night.py`):
  - jasność × 0,2, gamma 1,3, tryb IR (monochromatyczny),
  - szum Poissona i szum odczytu,
  - AGC do średniej jasności 0,30 (maks. ×4),
  - rozmycie 3×3, JPEG q45.
- Konfiguracja treningu:
  - 40 epok, patience 10,
  - AdamW, lr0 0,0005, lrf 0,1, cos_lr, warmup 1 epoka, close_mosaic 5,
  - augmentacja: hsv_h 0, hsv_s 0,3, hsv_v 0,5, degrees 10, fliplr 0,5,
  - rozdzielczość i batch jak w modelu bazowym.
- yolo26m-night: 800 px, batch 16, ok. 480 s/epokę, łącznie ok. 5,3 h.
  - Walidacja mieszana: mAP50-95 0,35 → 0,55, mAP50 0,537 → 0,715; od ok. 26. epoki lekko rośnie `val/cls_loss`.
  - Open Images, dzień: mAP50 0,788 → 0,779. Noc: mAP50 0,260 → 0,652, recall głowy 25% → 67%.
  - ChokePoint, recall głowy w nocy: P1 18,0% → 72,0%, P2 27,4% → 60,6%. W dzień: P1 95,8% → 87,6%, P2 82,3% → 75,2%.
  - Fałszywe głowy na pustej klatce (P1, dzień): 0,044 → 0.
- Model nocny pogarsza wynik w dzień, więc jest osobnym modelem przełączanym automatycznie (`is_night_frame`). Klatka jest nocna, gdy średnia różnica kanałów RGB ≤ 1,5 albo jasność ≤ 60 (liczone na co 8. pikselu). Próg koloru 6 odrzucono, bo dzienne klatki P1 mają 4,1–5,3.
- yolov8m-night, yolo26s-night i yolov8n-night są wytrenowane (foldery w `models/YOLO/`, niezacommitowane), ale **nieocenione**. Stacja ma obecnie ustawiony yolov8m-night jako model nocny.

**ONNX (5.6, 7.7):** jest `onnx_benchmark.py` i `NB05_ONNX.ipynb`, a onnxruntime-gpu i tf2onnx zostały zainstalowane (15.11). **W repozytorium nie ma wyników ONNX**, bo benchmarku nie uruchomiono.

## 5. Badania: środowisko i wyniki

**Sprzęt:** Windows 11, CPU AMD (Family 26 Model 68), GPU NVIDIA GeForce RTX 5070 Ti 16 GB, torch 2.14.1+cu130. DeepFace (TensorFlow) na Windows działa tylko na CPU, więc GPU przyspiesza cały benchmark tylko o ok. 25–35%.

**ChokePoint:**
- Źródło: Zenodo, record 815657.
- Pobrano:
  - P1E S1–S4: 12 folderów kamer C1–C3, 28 461 klatek,
  - P2E S1–S5,
  - groundtruth: 72 pliki XML.
- Klatki 800×600, 30 kl./s; analiza co 3. klatkę (10 kl./s).
- Adnotacje to współrzędne oczu, bez ramek twarzy. Ramkę wzorcową wyznaczono z rozstawu oczu: szerokość 3,18×, wysokość 4,37×, środek 0,35× poniżej oczu.
- P2E_S5 (tłum) nie ma etykiet oczu.
- ChokePoint nagrano w budynku, więc warunki zewnętrzne i noc są symulowane na tych samych klatkach. Takie scenariusze zlecił użytkownik: osobne testy w różnych warunkach, na zewnątrz przy różnym świetle, w pomieszczeniach i w tłumie.

**Benchmark komponentów** (`results/komponenty_2026-11-16_2154/p1` i `p2`):
- 900 próbek testowych, 25 osób w galerii, 3 przebiegi z losowaniem domowników, rejestracja zawsze w dzień, noc symulowana.
- Recall głowy YOLO:

| Model | Dzień P1 | Dzień P2 | Noc P1 | Noc P2 |
|---|---|---|---|---|
| yolo26m | 95,8% | 82,3% | 18,0% | 27,4% |
| yolov8m | 94,8% | 71,4% | 9,6% | 3,4% |
| yolov8n | 73,4% | 57,5% | 6,1% | 11,0% |
| yolo26s | 82,8% | 51,8% | 1,6% | 3,9% |

- yolov8m w dzień (P1) ma najlepsze F1 głowy: 96,7% (precyzja 98,6%, ok. 12 ms/klatkę). yolo26m ma 90,4% F1 i 0,162 fałszywej głowy na klatkę.

- Modele twarzy, dzień (P1):

| Model | Rank-1 | AUC | EER | TAR@FAR1% | FAR przy dawnym progu aplikacji | Najlepszy próg | ms/twarz |
|---|---|---|---|---|---|---|---|
| SFace | 0,949 ± 0,020 | 0,954 | 0,121 | 0,675 | 0,95 | 0,33 | ~19 |
| VGG-Face | 0,913 | 0,982 | 0,069 | 0,816 | 0,85 | 0,45 | ~48 |
| Facenet512 | 0,853 | 0,961 | 0,100 | 0,638 | 0,161 | 0,273 | ~84 |
| GhostFaceNet | 0,773 | 0,884 | 0,195 | 0,487 | 0,955 | 0,39 | ~92 |
| ArcFace | 0,719 | 0,622 | 0,440 | 0,048 | 1,0 | – | ~55 |
| Facenet | 0,619 | 0,723 | 0,354 | 0,031 | 0,969 | ~0,017 | ~85 |

- Noc (P1), rank-1: SFace 46,9% (AUC 0,733), VGG-Face 36,2%, Facenet512 13,8% (AUC 0,551, czyli prawie losowo).
- Próg SFace z DeepFace (0,593) dawał ok. 95% FAR, bo wycinki z YOLO nie mają wyrównanej twarzy. Dobrany próg 0,34 daje:
  - dzień P1: TAR 68%, FAR 8,6%,
  - dzień P2: TAR 39%, FAR 2,4%,
  - noc: FAR ≈ 0%, TAR < 10%.
- Wpływ wycinka YOLO (Facenet512, dzień): na czytelnych próbkach rank-1 jest wyższy niż na ramce wzorcowej (+0,7 do +8,5 pp). Gdy niewykryte głowy liczyć jako błąd, rank-1 spada do 69,7–82,8%.

**Osobna ewaluacja DeepFace** (`scripts/DeepFace/runs/facenet_deepface`, 500 par pozytywnych i 500 negatywnych; nazwa zbioru [brak w sesjach]):
- Facenet512, cosine, retinaface: acc 0,793, AUC 0,996, FAR 0,002, FRR 0,412, ~1,3 FPS.
- Ten sam model z detektorem „skip”: acc 0,665, ~5,9 FPS.
- Wniosek: detektor retinaface z wyrównaniem twarzy wyraźnie poprawia wyniki, ale jest kilka razy wolniejszy.

**Czasy** (`results/estimate.json`, GPU):
- odczyt klatki 2,9 ms, symulacja nocy 76,6 ms,
- YOLO: yolo26m 11,7 ms, yolov8m 10,4 ms, yolo26s 8,1 ms, yolov8n 5,7 ms,
- embedding: SFace 18,7 ms; ArcFace i VGG-Face ~53,5 ms; Facenet512, Facenet i GhostFaceNet ~85–86 ms.

CPU (`pomiar_cpu.json`): yolov8m 163 ms/klatkę, yolo26m 177 ms (w tłumie 195 ms), yolov10m 147 ms, yolo26s 50 ms; embedding Facenet512 97 ms. Szacowany czas pełnego benchmarku: 21,3 h na GPU, 28,9 h na CPU.

**Testy wstępne (quick, 14.11):** w `results/2026-11-14_2133_P2E_oswietlenie_quick` i `..._tlum_quick` są raporty i wykresy (F1, TAR i fałszywe alarmy wg warunków, recall głowy, czas wobec liczby twarzy). Zrobiono je na starym modelu (`desktop/best`).

**Czego jeszcze nie ma:**
- pełnego benchmarku systemu (NB02) z SFace i nowymi progami (7.5),
- testu obciążenia 1/2/4/8 kamer (7.8): skonfigurowano go 15.11 (dzień i noc, 3 powtórzenia, maks. 10 FPS, 10 domowników, Facenet512, stary model), ale wyników w repozytorium nie ma,
- ONNX (7.7),
- oceny modeli nocnych innych niż yolo26m,
- testu na prawdziwej kamerze IR.

**Testy automatyczne:** Guardian.API 94, Guardian.APP.Core 33, Guardian.Desktop 69; wszystkie przechodzą. Migrację v4→v5 sprawdzono na kopii prawdziwej bazy.

## 6. Materiały graficzne w repozytorium

- `models/YOLO/yolo26m-night_V1_S10842_E40_IMG800_B16/`:
  - `results.png`, krzywe PR/F1/P/R, macierz pomyłek, `train_batch*`, `val_batch*_pred`,
  - `porownanie_walidacja.csv`, `porownanie_chokepoint.csv`.
- `models/YOLO/comperason/`: `tabela_zbiorcza.csv`, `wykres_mAP_vs_FPS.png`, `wykres_radar.png`.
- `scripts/YOLO/runs/detect/yolo26m_V1_S10000_E150_IMG800_B16/`: `BoxF1_curve.png`, `BoxPR_curve.png`, `confusion_matrix_normalized.png`, `results.png`.
- `scripts/Benchmark_ChokePoint/results/komponenty_2026-11-16_2154/p1/`: `KOMPONENTY_RAPORT.md` / `.docx`, `charts/K1_modele_twarzy.png`, `K2_yolo.png`, `K3_wplyw_wyciecia.png`.
- `scripts/Benchmark_ChokePoint/`: `podglad_dzien_noc.jpg`, `podglad_warunkow.jpg`.
- `scripts/DeepFace/runs/facenet_deepface/`: `roc_and_distances*.png`, `accuracy_vs_speed.png`.

Diagramy do narysowania:
- architektura API / Desktop / APP,
- potok analizy z przełączaniem dzień/noc,
- schemat blokowy decyzji trackera (`_decide_reason`),
- ERD bazy,
- sekwencja logowania na stacji i przepływ incydentu stacja → API → aplikacja mobilna,
- przepływ tokenów w aplikacji mobilnej,
- schemat detektora jedno- i dwuetapowego,
- tabela „kto co widzi”.

## 7. Mocne i słabe strony (do rozdziału 8)

**Mocne:**
- przetwarzanie lokalne,
- tani filtr ruchu ogranicza uruchamianie YOLO,
- progi uzasadnione empirycznie (F1, benchmark),
- decyzja wieloklatkowa i 5 poziomów czułości,
- automatyczny model nocny (np. recall głowy w nocy P1: 18% → 72%),
- jeden model embeddingów upraszcza bazę i API,
- izolacja rodzin wymuszana przez serwer,
- stacja działa offline, a wysyłka jest ponawiana,
- bezpieczne przechowywanie sekretów,
- powtarzalny benchmark (ziarna, 3 przebiegi),
- testy automatyczne.

**Słabe i ograniczenia:**
- noc tylko symulowana, tą samą rodziną degradacji co w treningu, więc wynik może być zawyżony,
- model nocny gorszy w dzień (−7 do −8 pp.),
- rozpoznawanie twarzy w nocy TAR < 10%,
- w dzień SFace przy progu 0,34 przepuszcza 8,6% obcych (P1),
- progi dobrane na tych samych danych, na których są raportowane,
- wycinki twarzy bez wyrównania,
- brak śledzenia osób: luka „domownik, potem obcy” w jednym zdarzeniu (ByteTrack jako kierunek rozwoju),
- progi liczone w klatkach, więc zależne od FPS (alternatywa: próg w sekundach albo okno „k z n”),
- brak synchronizacji z API do stacji (statusy i usunięcia), stacja nie widzi incydentów innych stacji rodziny,
- ścieżki bezwzględne w SQLite,
- brak detektora dwuetapowego do porównania,
- DeepFace na Windows tylko na CPU,
- push wyłączony, `allowBackup="true"`.

## 8. Źródła

W sesjach nie padły artykuły naukowe. Wspomniano tylko:
- dokumentację i domyślne progi DeepFace,
- dokumentację Ultralytics (ByteTrack przez `model.track`),
- NIST FRVT (systemy produkcyjne przy FAR ≤ 0,1%),
- ByteTrack i SORT,
- ChokePoint (Zenodo 815657) i Open Images V7.

**Bibliografię trzeba zbudować od zera.** Kandydaci:
- detektory: YOLO (Redmon i in.), YOLOv8/YOLO11/YOLO26 (Ultralytics), YOLOv10 (Wang i in.), SSD (Liu i in.), MobileNetV3 (Howard i in.), Faster R-CNN (Ren i in.),
- rozpoznawanie twarzy: FaceNet (Schroff i in.), ArcFace (Deng i in.), SFace (Zhong i in.), VGG-Face (Parkhi i in.), GhostFaceNets, DeepFace (Serengil),
- zbiory danych: ChokePoint (Wong i in., 2011), Open Images (Kuznetsova i in.),
- śledzenie: ByteTrack (Zhang i in.),
- detekcja ruchu: przegląd metod background subtraction (np. MOG2 – Zivkovic).

## 9. Pytania otwarte do autora (brak odpowiedzi w sesjach)

1. Tytuł pracy (PL i EN), promotor, kierunek, nr albumu, rodzaj studiów, termin oddania, oczekiwana liczba stron.
2. Czy promotor zaakceptował obecny spis treści? Czy dostosowujemy go do szablonu (Wprowadzenie + Cel i zakres jako rozdziały 1 i 2)?
3. Co miało być w 5.3 i 7.1? Propozycja: 5.3 fine-tuning na noc, 7.1 cel i plan badań.
4. Format pisania: Word na szablonie WEAiI, LaTeX czy Markdown z konwersją?
5. Rozdział 3: które systemy porównać? Propozycja: komercyjne Ring, Nest, Eufy, Reolink, Hikvision; open source Frigate, Shinobi, ZoneMinder, Home Assistant + Double Take.
6. Czy promotor wskazał źródła lub liczbę pozycji bibliografii?
7. Czy praca jest indywidualna i czy cały system (Desktop, API, APP) jest wkładem autora? Jakie kody nieoryginalne trzeba wymienić?
8. Czy przed pisaniem rozdziału 7 uruchamiamy: pełny benchmark NB02 z SFace i progami 0,34 / 8 / 5, test obciążenia NB04 na aktualnym modelu, ONNX NB05 i ocenę wszystkich 4 modeli nocnych?
9. Czy będzie test na prawdziwej kamerze IR albo nagraniach nocnych?
10. Jaka jest teza pracy, czyli główny praktyczny wniosek, który praca ma wykazać?
11. Kolejność pisania. Propozycja: najpierw rozdziały 4 i 6 (materiał kompletny), potem 5, 7 po dokończeniu badań, a na końcu 1–3 i 8.
