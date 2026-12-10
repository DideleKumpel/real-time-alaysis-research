# Podsumowanie sesji: wybór modeli, benchmark w notatnikach, fine-tuning YOLO na noc

## 1. Temat i cel
Na podstawie wyników benchmarku ChokePoint wybrano najlepsze modele detekcji (YOLO) i rozpoznawania twarzy (DeepFace) do systemu Guardian. Przebudowano aplikację desktopową, API i bazy pod te modele. Benchmark przeniesiono do notatników Jupyter, a modele YOLO dotrenowano (fine-tuning) do pracy w nocy.

## 2. Co zostało zrobione

**Benchmark w notatnikach** (`scripts/Benchmark_ChokePoint/`)
- 6 notatników generowanych przez `notebooks_src/build_notebooks.py`; logika zostaje w modułach `.py`, które notatniki importują:
  - `NB01_Dane_i_szacowanie.ipynb` — kontrola danych i szacowanie czasu,
  - `NB02_Benchmark_jakosci.ipynb` — benchmark jakości, funkcja `run_part(scenariusz, przebieg, yolo)`,
  - `NB03_Statystyki_komponentow.ipynb` — statystyki komponentów,
  - `NB04_Test_obciazenia.ipynb` — test obciążenia,
  - `NB05_ONNX.ipynb` — porównanie z ONNX,
  - `NB06_Ilustracje.ipynb` — ilustracje.
- Każdy kawałek zapisuje wyniki od razu (pliki `.done`), więc po przerwaniu można wznowić.
- Pominięte: `run_scenarios.py` (odwołuje się do nieistniejącego `cfg.ENROLL_SESSIONS`) i `pomiar_czasu.py` (pokrywa się z NB01).

**Guardian.Desktop**
- Detekcja YOLO:
  - domyślny model `yolo26m`,
  - aplikacja obsługuje tylko 4 modele z preselekcji: `YOLO_MODELS` w `app/config/settings.py`, pliki `models/yolo26m.pt`, `yolov8m.pt`, `yolo26s.pt` (dawny `best.pt`), `yolov8n.pt`,
  - stare identyfikatory modeli są mapowane na nowe (`legacy_model_id` w `app/services/settings_service.py`).
- Model nocny YOLO:
  - `ai/yolo_detector.py`: funkcja `is_night_frame` i `YoloDetector.set_night_model`; detektor sam przełącza model dla klatek nocnych,
  - modele `*-night_*` z `models/YOLO/` można wybrać tylko jako model nocny,
  - w ustawieniach jest pole „Model nocny”.
- Rozpoznawanie twarzy:
  - tylko SFace (`FACE_MODEL`, `FACE_THRESHOLD` w `app/config/settings.py`),
  - usunięte: wybór modelu w ustawieniach, `FaceEmbedder.set_model`, import bazy z prototypu (`face_database.pkl`), przełączanie modelu w `MonitoringService`.
- Baza SQLite v5 (`app/repositories/database.py`):
  - jeden aktualny schemat,
  - `face_embeddings` bez kolumny `model`, unikalna para (`sample_id`, `variant`),
  - migracja v4→v5 usuwa wektory innych modeli niż SFace i robi kopię `guardian.db.v4.bak`,
  - bazy starsze niż v4 są odrzucane.
- Klient API i synchronizacja (`app/api/device.py`, `face_sync.py`, `sync_service.py`) bez pola `model`.

**Guardian.API**
- `FaceEmbedding` bez pola `Model`.
- DTO i endpointy bez `model` i `?model=`; `DeviceSettingsDto` bez `FaceModel`.
- `EmbeddingValidator`: `Model = "SFace"`, `Dimension = 128`.
- Migracja EF `SingleFaceModel`:
  - usuwa wektory, które nie są SFace albo nie mają 128 elementów,
  - podbija `families.face_data_version`, więc stacje pobiorą pełną migawkę.
- Zaktualizowane `Guardian.API.http` i `docs/` (`api-plan.md`, `database-design.md`, `etap-1-2-instrukcja.md`).

**Guardian.APP (mobilna):** bez zmian w kodzie — nie używa modelu ani embeddingów.

**Fine-tuning na noc** (`scripts/YOLO/`)
- Generator `notebooks_src/build_night_finetune.py` to szablon: jeden profil na model plus tryb kilku modeli (`yolo26s+yolov8n`).
- Notatniki:
  - `YOLO_Night_FineTuning.ipynb` — yolo26m,
  - `YOLO_Night_FineTuning_yolov8m.ipynb` — yolov8m, z `SET_AS_NIGHT_MODEL = True`,
  - `YOLO_Night_FineTuning_yolo26s_yolov8n.ipynb` — dwa modele po kolei, do ręcznego uruchomienia.
- Wytrenowane modele:
  - `models/YOLO/yolo26m-night_V1_S10842_E40_IMG800_B16/` (wagi, `results.csv`, wykresy, `porownanie_walidacja.csv`, `porownanie_chokepoint.csv`),
  - `models/YOLO/yolov8m-night_V1_S10842_E40_IMG800_B16/`.

**Repozytorium**
- `.gitignore`:
  - wyjątek `!models/YOLO/**`, żeby wykresy z uczenia trafiały do repozytorium,
  - `Guardian.Desktop/data/camera_registry.json` nie jest już śledzony.
- Usunięte tymczasowe foldery walidacji w `scripts/YOLO/runs/detect/` (`val*`).
- Commity lokalne (bez push):

| Commit | Treść |
|---|---|
| `ea5fba4` | notatniki benchmarku |
| `43ad449` | yolo26m, model nocny, SFace |
| `15dcebf` | yolo26m-night |
| `6f680d3` | porządki w repozytorium |
| `ace201b` | 4 modele YOLO |
| `0e53eb6` | notatnik yolov8m i wykresy yolo26m-night |
| `3581e85` | dokumentacja |

## 3. Kluczowe decyzje i uzasadnienie

- **Domyślny YOLO = yolo26m.**
  - Ma najwyższy recall głowy w symulowanej nocy (18,0% P1, 27,4% P2; pozostałe modele 1,6–11%).
  - Jest najlepszy łącznie w dzień (95,8% P1, 82,3% P2).
  - Odrzucono yolov8m: w P1 w dzień miał lepsze F1 głowy (96,7% wobec 90,4%), ale w nocy był wyraźnie słabszy.
- **Tylko 4 modele YOLO w aplikacji.**
  - yolo11m/s i yolov10m/s są zdominowane w `tabela_zbiorcza.csv`: gorsza jakość przy tej samej lub mniejszej szybkości.
- **Model nocny jako osobny, przełączany automatycznie.**
  - Fine-tuning pogarsza wynik w dzień na ChokePoint, więc w dzień zostaje model bazowy.
- **Wykrywanie klatki nocnej.**
  - Kryteria: średnia różnica kanałów RGB ≤ 1,5 albo jasność ≤ 60 (skala 0–255, liczone na co 8. pikselu).
  - Próg 6 odrzucono: dzienne klatki P1 mają kolor ok. 4,1–5,3 i byłyby błędnie uznane za noc. Klatki IR z symulacji mają kolor 0,0.
- **Jeden model twarzy: SFace.**
  - Jest najlepszy w nocy w obu scenariuszach, najlepszy lub drugi w dzień i najszybszy.
  - Drugi model „nocny” odrzucono: w nocy żaden model nie rozpoznaje domowników (TAR < 10%), a podwoiłby embeddingi i pamięć.
  - VGG-Face odrzucono: w P2 przepuszczał 19% obcych przy progu 0,36, był ok. 2,5× wolniejszy i ma ok. 500 MB wag.
  - Facenet512 odrzucono: w nocy przyjmował 77–91% obcych jako domowników.
- **Migracja bazy zamiast czyszczenia przy starcie.**
  - Aplikacja jest lokalną betą na jednym komputerze, więc stare migracje (v1–v3) usunięto.
- **Dane do fine-tuningu.**
  - Nocne wersje zdjęć Person&Head robi `night.py` z losowymi parametrami dla każdego zdjęcia (domain randomization).
  - Trening na mieszance dzień + noc, żeby model nie zapomniał dnia.
  - Ocena na ChokePoint, którego nie było w treningu.
- **Notatniki zamiast skryptów `.py` przy treningu.**
  - Wymaganie użytkownika. Nocne uruchamianie notatników z zewnętrznego skryptu (`run_night_finetunes.py`, nbclient) wycofano na rzecz ręcznego „Run All”.

## 4. Wyniki

**Benchmark komponentów (`komponenty_2026-11-16_2154`)**
- Warunki: wycinek twarzy z ground truth, 3 losowania domowników, rejestracja w dzień, noc symulowana.
- Recall głowy YOLO:

| Model | Dzień P1 | Dzień P2 | Noc P1 | Noc P2 |
|---|---|---|---|---|
| yolo26m | 95,8% | 82,3% | 18,0% | 27,4% |
| yolov8m | 94,8% | 71,4% | 9,6% | 3,4% |
| yolov8n | 73,4% | 57,5% | 6,1% | 11,0% |
| yolo26s | 82,8% | 51,8% | 1,6% | 3,9% |

- Modele twarzy, rank-1 w dzień (P1): SFace 94,9%, VGG-Face 91,3%, Facenet512 85,3%.
- Modele twarzy, rank-1 w nocy (P1): SFace 46,9%, VGG-Face 36,2%, Facenet512 13,8%.
- Czas na twarz: SFace ok. 19–22 ms, Facenet512 ok. 84–107 ms.

**Przegląd progów SFace** (na zapisanych macierzach odległości)

| Warunki | TAR | FAR |
|---|---|---|
| Dzień P1, próg 0,34 | 68% | 8,6% |
| Dzień P2, próg 0,34 | 39% | 2,4% |
| Noc, próg 0,34 | — | ≈ 0% |
| Próg DeepFace 0,593 | — | ok. 95% |

- Facenet512 przy progu 0,30 w nocy: FAR 77% (P1) i 91% (P2).

**Fine-tuning yolo26m-night**
- Konfiguracja: 40 epok, 800 px, batch 16, AdamW, lr0 0,0005, cos_lr, patience 10; czas ok. 5,3 h.
- Statystyki uczenia (walidacja mieszana dzień + noc):
  - mAP50-95 0,35 → 0,55, mAP50 0,537 → 0,715,
  - najlepsza ostatnia epoka,
  - od ok. 26. epoki lekko rośnie `val/cls_loss` (pierwszy sygnał przeuczenia).
- Walidacja Open Images, dzień: mAP50 0,788 → 0,779; recall głowy 80,5% → 80,0%.
- Walidacja Open Images, noc: mAP50 0,260 → 0,652; recall głowy 25% → 67%.
- ChokePoint, recall głowy:

| Scenariusz | Noc | Dzień |
|---|---|---|
| P1 | 18,0% → 72,0% | 95,8% → 87,6% |
| P2 | 27,4% → 60,6% | 82,3% → 75,2% |

- Fałszywe głowy na pustej klatce: 0,044 → 0 (P1, dzień).

**yolov8m-night:** wytrenowany przez użytkownika; brak danych o wynikach — notatnik zapisany bez wyników komórek, porównania nie liczono w czacie.

**Testy automatyczne (wszystkie przechodzą)**

| Moduł | Liczba testów |
|---|---|
| Guardian.API | 94 |
| Guardian.APP.Core | 33 |
| Guardian.Desktop | 69 |

- Migracja v4→v5 sprawdzona na kopii prawdziwej bazy:
  - usunięto 118 starych wektorów (Facenet ×6 i Facenet512 ×112),
  - przeliczono SFace dla 16 zdjęć (112 wektorów: 7 wariantów × 16 zdjęć),
  - 3 osoby i 7 incydentów zostały.
- Smoke testy wszystkich notatników (zmniejszona konfiguracja) przeszły.

## 5. Technologie, modele, dane

- **Python 3.11.9:**
  - Ultralytics 8.4.21,
  - DeepFace / TensorFlow (wersja: brak danych),
  - OpenCV, pandas, nbformat 5.11.1, nbclient 0.11.0, ipykernel 7.2.0.
- **.NET 10 / ASP.NET Core:**
  - EF Core 10 (narzędzie `dotnet ef` 10.0.13),
  - PostgreSQL (wersja 18 wg `PODSUMOWANIE-PRAC.md`),
  - .NET MAUI.
- **Modele YOLO:** yolo26m/s, yolov8m/n trenowane na Person&Head (Open Images V7, klasy Person i Human head; 8000 zdjęć treningowych, 2842 walidacyjne).
- **Modele twarzy:** SFace (128 wymiarów); w porównaniach także Facenet512, Facenet, ArcFace, VGG-Face, GhostFaceNet.
- **Zbiór testowy:** ChokePoint (P1E, P2E, sesje S1–S4, kamery C1–C3).
- **Symulacja nocy (`night.py`):**
  - jasność × 0,2 i gamma 1,3,
  - tryb IR (obraz monochromatyczny),
  - szum Poissona i szum odczytu,
  - AGC (automatyczne wzmocnienie) do średniej jasności 0,30, maks. ×4,
  - rozmycie 3×3,
  - kompresja JPEG q45.

## 6. Problemy i rozwiązania

- **Próg koloru IR = 6 łapał dzienne klatki P1:** obniżony do 1,5.
- **Próg SFace z DeepFace (0,593) dawał ok. 95% FAR:** wycinki z YOLO nie mają wyrównanej twarzy. Dobrano 0,34 na zapisanych macierzach odległości.
- **Na Windows zmiana `freeze`/`hash()` niestabilna:** do ziarna generatora nocnych zdjęć użyto `zlib.crc32` zamiast `hash()`.
- **Ewaluacja z DataLoaderem na Windows się wysypywała:** potrzebna osłona `if __name__ == "__main__"` i `workers=0`.
- **Notatniki zapisane bez wyników:** w notatnikach yolo26m i yolov8m nie było outputów. Dla yolo26m porównania policzono ponownie skryptem i zapisano do CSV; szablon notatnika zapisuje teraz CSV sam.
- **Błędy przy commitach:** jeden commit się nie zapisał (ignorowany plik w `git add`), więc lokalne commity przebudowano. Podczas edycji repozytorium raz wycięła się klasa i plik przywrócono z gita.
- **Nocne uruchomienie dwóch notatników:** zatrzymanie procesu najpierw zablokował system uprawnień; zatrzymano go po wyraźnej prośbie użytkownika i przygotowano jeden notatnik do ręcznego uruchomienia.

## 7. Niedokończone / otwarte

- Fine-tuning yolo26s i yolov8n: notatnik `YOLO_Night_FineTuning_yolo26s_yolov8n.ipynb` jest gotowy, ale nieuruchomiony.
- Brak oceny yolov8m-night; jest ustawiony jako model nocny stacji (`night_yolo_model`).
- Niezacommitowane:
  - folder `models/YOLO/yolov8m-night_…`,
  - notatnik dwóch modeli,
  - zmiany generatora,
  - `SET_AS_NIGHT_MODEL = True` w notatniku yolov8m.
- Lokalną bazę API trzeba zmigrować (`dotnet ef database update`); nie wiadomo, czy zostało to zrobione.
- Pełny benchmark systemu (NB02) z SFace i nowymi progami nie był uruchamiany; progi dobrano na danych z benchmarku komponentów.
- Noc jest tylko symulowana; brak testu na prawdziwej kamerze IR.
- `run_scenarios.py` jest niesprawny (`cfg.ENROLL_SESSIONS`).

## 8. Źródła

- W rozmowie nie padły artykuły ani linki.
- Odwołania tylko do dokumentacji i zachowania bibliotek:
  - progi kosinusowe rekomendowane przez DeepFace,
  - zachowanie Ultralytics (`results.csv`, `exist_ok`),
  - multiprocessing w Pythonie na Windows (wymóg osłony `__main__`).
- Brak danych bibliograficznych.

## 9. Przydatność dla rozdziałów pracy

- **Architektura:**
  - jeden model embeddingów w całym systemie,
  - przełączanie modelu dzień/noc,
  - schemat bazy v5 i migracja API.
- **Implementacja:**
  - `is_night_frame`, `YoloDetector` z modelem nocnym, `EmbeddingValidator`,
  - migracje bazy (SQLite i EF Core),
  - notatniki benchmarku.
- **Badania i wyniki:**
  - tabele z sekcji 4,
  - fine-tuning na noc (domain randomization, metryki przed i po).
- **Wnioski:** kompromis dzień/noc i ograniczenia symulowanej nocy.

## a) Ostatecznie wybrane parametry

- **YOLO:**
  - domyślny `yolo26m`,
  - model nocny: przez fine-tuning; obecnie stacja ma ustawiony yolov8m-night.
- **Klatka nocna:** `NIGHT_MAX_COLOR = 1,5`, `NIGHT_MAX_BRIGHTNESS = 60`.
- **Twarze:**
  - SFace, `FACE_THRESHOLD = 0,34` dla czułości 3,
  - próg skalowany profilem czułości: 0,408 / 0,374 / 0,34 / 0,323 / 0,306 dla poziomów 1–5.
- **Fine-tuning:**
  - 40 epok, patience 10, AdamW, lr0 0,0005, lrf 0,1, cos_lr, warmup 1 epoka, close_mosaic 5,
  - augmentacja: hsv_h 0, hsv_s 0,3, hsv_v 0,5, degrees 10, fliplr 0,5,
  - rozdzielczość i batch jak w modelu bazowym (800/16 dla m; 640/32 dla yolo26s; 640/16 dla yolov8n),
  - nocne kopie 1:1 do zdjęć dziennych, 85% w trybie IR.
- **Uzasadnienia:** sekcja 3.

## b) Sprzęt i warunki pomiarów

- **Komputer:**
  - Windows 11,
  - CPU AMD (Family 26 Model 68),
  - GPU NVIDIA GeForce RTX 5070 Ti, 16 GB.
- **Czas uczenia:**
  - bazowy yolo26m ok. 175 s/epokę (8000 + 2842 zdjęć, 800 px),
  - yolo26m-night ok. 480 s/epokę, łącznie 5,3 h,
  - yolov8m bazowy ok. 141 s/epokę,
  - yolo26s-night ok. 145–154 s/epokę (640 px; przerwane uruchomienie).
- **ChokePoint:** 800×600, 30 kl./s, analiza 10 kl./s (co 3. klatka).
- **Szybkości na CPU** (z `tabela_zbiorcza`): yolo26s ok. 29 kl./s, yolov8n ok. 53 kl./s.
- **SFace:** pojedyncze wywołanie embeddingu w teście 6 ms; w benchmarku komponentów ok. 19–22 ms na twarz.

## c) Rysunki i tabele do pracy

- Wykresy uczenia yolo26m-night w `models/YOLO/yolo26m-night_…/`:
  - `results.png` — krzywe strat i mAP per epoka,
  - `BoxPR_curve.png`, `BoxF1_curve.png`, `BoxP_curve.png`, `BoxR_curve.png` — krzywe PR, F1, precyzji i recall,
  - `confusion_matrix*.png` — macierz pomyłek,
  - `train_batch*.jpg` — przykładowe batche z nocnymi obrazami,
  - `val_batch*_pred.jpg` — predykcje na walidacji.
- Tabele CSV:
  - `porownanie_walidacja.csv` — model bazowy i po fine-tuningu, dzień i noc,
  - `porownanie_chokepoint.csv` — recall głowy, czytelne twarze, fałszywe detekcje.
- Wykresy benchmarku komponentów: `charts/K1_modele_twarzy.png`, `K2_yolo.png`, `K3_wplyw_wyciecia.png` oraz `KOMPONENTY_RAPORT.md` i `.docx`.
- Podglądy:
  - `podglad_dzien_noc.jpg` — porównanie dzień / noc,
  - komórka notatnika fine-tuningu: dzień, noc z benchmarku i losowe noce.
- Tabele z sekcji 4 (recall YOLO dzień/noc, TAR/FAR SFace i Facenet512, przed i po fine-tuningu).
- Brak gotowych diagramów architektury; można narysować przepływ: klatka → wykrycie nocy → model dzienny lub nocny → SFace → werdykt.

## d) Mocne i słabe strony

**Mocne:**
- duża poprawa wykrywania głów w nocy (np. P1: 18% → 72%),
- automatyczne przełączanie modelu bez ingerencji użytkownika,
- jeden model embeddingów upraszcza kod, bazę i API, a SFace jest szybki,
- decyzje oparte na powtarzalnym benchmarku (3 przebiegi, ziarna, raporty),
- notatniki pozwalają liczyć benchmark kawałkami,
- spójne migracje danych.

**Słabe:**
- noc tylko symulowana, i to tą samą rodziną degradacji co w treningu, co grozi zawyżeniem wyniku,
- model nocny gorszy w dzień (P1 −8 pp., P2 −7 pp.),
- rozpoznawanie twarzy w nocy nadal bardzo słabe (TAR < 10%) — fine-tuning poprawił tylko detekcję,
- w dzień SFace przy progu 0,34 w P1 przepuszcza 8,6% obcych,
- progi dobrane na tych samych danych, na których są raportowane,
- pełny benchmark systemu z nowymi ustawieniami nie był uruchamiany,
- brak testów na prawdziwej kamerze IR.
