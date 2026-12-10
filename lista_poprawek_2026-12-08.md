# Lista poprawek po wykryciu przecieku walidacji (8.12.2026)

Stan: 8.12.2026, 22:30. Zaznaczaj `[x]`, gdy punkt jest zrobiony. Kolejność = kolejność pracy.

## 1. Co się stało (krótko)

- Folder walidacyjny Person&Head V1 zawierał pliki z wcześniejszych eksportów: 1 461 z 2 842 zdjęć walidacyjnych to te same pliki co w treningu (identyczne MD5).
- Na 1 381 zdjęciach rozłącznych wszystkie 8 modeli V1 ma mAP@0.5 0,379–0,425 (wcześniej ok. 0,78 dla wariantów m). Ranking modeli znika.
- Decyzje Dawida (8.12):
  - trenujemy wszystko od nowa (V2), w pracy będą tylko wyniki V2;
  - stacja używa **jednego modelu na całą dobę** (wersja po fine-tuningu dzień + noc), bez przełączania dzień/noc.

## 2. Kod i notatniki — zrobione

- [x] Ponowna walidacja V1 na części rozłącznej (`scripts/YOLO/output/walidacja_rozlaczna_2026-12-08/`).
- [x] `scripts/YOLO/YOLO_Training_V2.ipynb` (generator: `notebooks_src/build_day_training_v2.py`):
  - zbiór: 12 000 zdjęć z podziału **train** Open Images, walidacja z oficjalnego podziału **validation**;
  - tylko zdjęcia z obiema klasami, bez ramek grupowych (`IsGroupOf`);
  - nowy folder `datasets/Person&Head_DataSet_V2`, kontrola MD5 train/val, listy w `splits/`, liczności w `splits/licznosci.json`;
  - 8 modeli, każdy w osobnej komórce (5a–5h), parametry treningu jak w V1 (`args.yaml`), wznawianie od `last.pt`.
- [x] `scripts/YOLO/YOLO_Night_FineTuning_V2.ipynb` (generator: `build_night_finetune.py --v2`): 4 modele nocne z modeli V2, nowe foldery `…_V2`, `SET_AS_NIGHT_MODEL = False`.
- [x] `scripts/YOLO/YOLO_Summary_Of_Results_V2.ipynb`: tabela i 6 wykresów jak w V1, wyniki w `models/YOLO/comperason_V2/`, mAP przy rozmiarze wejścia z treningu, FPS przy 640 px.
- [x] Stacja (`Guardian.Desktop`): jeden model na całą dobę.
  - `app/services/settings_service.py`: dla każdego z 4 modeli oferowana jest najnowsza wersja `<model>-night_*`, a bez niej model bazowy; `night_yolo_model_path()` zwraca zawsze `None`.
  - `app/views/settings_view.py`: usunięte menu „Model nocny”.
  - `app/models/app_settings.py`, `app/config/settings.py`: komentarze.
  - `tests/test_services.py`: testy zaktualizowane, dodany test „wersja nocna zastępuje bazową”; 69 testów zaliczonych, 1 pominięty (kopia kodu w chmurze).
  - Różnica: `guardian_jeden_model/zmiany.diff`.
- [x] Dokumentacja:
  - `Guardian.Desktop/README.md`: sekcja „Model YOLO”;
  - `kontekst/eksport_kontekstu_pracy.md`: przeciek, V2, jeden model, sekcja „Zmiany 8.12.2026”;
  - `kontekst/problemy_do_rozwiazania.md`: nowe punkty;
  - `plany/plan_calej_pracy.md`: decyzje D1, V2 i „jeden model”.

## 3. Do sprawdzenia przez Dawida

- [ ] Uruchomić stację i sprawdzić Ustawienia: jedno menu, model `yolo26m-night_V1_…` wybrany automatycznie.
- [ ] `python -m pytest tests` na swoim komputerze.
- [ ] Po komórce 3 w `YOLO_Training_V2`: `splits/licznosci.json` (czy filtr `IsGroupOf` działa i ile zostało zdjęć).

## 4. Trening i badania V2 — do zrobienia

- [ ] Trening 8 modeli V2 (w toku od 8.12, ok. 11 h YOLO26m, 9 h YOLOv8m, 5 h YOLO26s, 2 h YOLOv8n; reszta podobnie).
- [ ] Porównanie V1 i V2 na 1 381 zdjęciach rozłącznych i na ChokePoint → **decyzja, czy V2 zostaje**.
- [ ] Trening 4 modeli nocnych V2 (ok. 8 h dla YOLO26m).
- [ ] `YOLO_Summary_Of_Results_V2.ipynb` → tabela i wykresy do rozdz. 5.
- [ ] Benchmarki ChokePoint (NB02–NB04) na modelach V2 w trybie „jeden model na całą dobę” (nazwy folderów V2 w konfiguracji benchmarku).
- [ ] Ustawić w stacji model V2 (wybierze się sam, gdy pojawi się folder `yolo26m-night_V2_…`).

## 5. Praca inżynierska — do przepisania po wynikach V2

- [ ] **5.1** Zbiór: nowy opis (podział train/validation Open Images, filtr obu klas, bez ramek grupowych), tab. 5.1 z `licznosci.json`; usunąć zdanie o plikach z wcześniejszych eksportów.
- [ ] **5.2** Trening: liczba zdjęć 12 000, reszta parametrów bez zmian.
- [ ] **5.4** Tab. 5.4, rys. 5.3 (z `comperason_V2`) i wnioski; uzasadnienie modelu domyślnego.
- [ ] **5.4** Akapit nocny i tab. 5.5: model po fine-tuningu działa całą dobę; usunąć przełączanie, wzór (5.2) „kryterium klatki nocnej” i notkę D3.
- [ ] **6.2.2** Potok analizy: bez przełączania dzień/noc; rys. 6.2 bez rozgałęzienia.
- [ ] **Rozdz. 7**: wszystkie wyniki ChokePoint i testy obciążenia na modelach V2.
- [ ] **8.3** Ograniczenia: usunąć punkt o walidacji z przeciekiem (V1 nie występuje w pracy); zostaje „jeden model gorszy w dzień niż bazowy” (jeśli V2 to potwierdzi).
- [ ] Rejestr źródeł: sprawdzić użycia [33] i [87] po zmianie opisu zbioru.
