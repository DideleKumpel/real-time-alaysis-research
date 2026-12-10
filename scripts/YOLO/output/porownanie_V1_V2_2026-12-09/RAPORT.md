# Porownanie YOLO26m V1 / V2a / V2b (2026-12-09 14:09)

Parametry oceny: imgsz=800, conf/iou domyslne ultralytics (val), device=0.

## Modele
- V1: `models/YOLO/yolo26m_V1_S10000_E150_IMG800/weights/best.pt`
- V2a: `models/YOLO/yolo26m_V2_S10000_E150_IMG800/weights/best.pt`
- V2b: `scripts/YOLO/runs/detect/yolo26m_V2_S12000_E150_IMG800/weights/best.pt` (migawka z 2026-12-09 13:34, skopiowana do `wagi/V2b_best.pt`)

## Zbiory oceny
- rozlaczna_1381: caly `Person&Head_DataSet_V2/images/val` (1381 zdjec, rozlaczne z treningiem V1 i V2a)
- obie_klasy: podzbior powyzszego, tylko zdjecia z etykietami obu klas (209 zdjec)
- nowa_walidacja: `Person&Head_DataSet_V2_train12k` split val

## Wyniki
| model | zbior | n | mAP50 | mAP50-95 | P | R | AP50 Person | AP50 Head |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| V1 | rozlaczna_1381 |  | 0.415 | 0.275 | 0.514 | 0.416 | 0.363 | 0.466 |
| V1 | obie_klasy |  | 0.438 | 0.298 | 0.617 | 0.360 | 0.381 | 0.495 |
| V1 | nowa_walidacja |  | 0.929 | 0.803 | 0.961 | 0.871 | 0.930 | 0.927 |
| V2a | rozlaczna_1381 |  | 0.464 | 0.299 | 0.509 | 0.482 | 0.409 | 0.518 |
| V2a | obie_klasy |  | 0.505 | 0.318 | 0.552 | 0.499 | 0.456 | 0.553 |
| V2a | nowa_walidacja |  | 0.832 | 0.605 | 0.819 | 0.735 | 0.803 | 0.862 |
| V2b | rozlaczna_1381 |  | 0.277 | 0.180 | 0.297 | 0.475 | 0.201 | 0.353 |
| V2b | obie_klasy |  | 0.482 | 0.309 | 0.522 | 0.584 | 0.273 | 0.691 |
| V2b | nowa_walidacja |  | 0.622 | 0.391 | 0.658 | 0.715 | 0.493 | 0.750 |

## Kontrola przecieku: rozlaczna_1381 vs train12k/images/train (8337 zdjec)
- wspolne nazwy plikow: 0
- wspolne nazwy bez rozszerzenia: 0
- wspolne MD5: 0


## Miary aplikacji Guardian (aplikacja.py)

Próg pewności YOLO = 0.45 (profil czułości aplikacji), detektor `YoloDetector` z aplikacji.
ChokePoint: P1 900 próbek, P2 1038 próbek; noc = `DEFAULT_NIGHT`;
puste klatki: 540 (P1+P2, dzień i noc). Czytelny wycinek: min. bok ramki głowy ≥ 60 px.
CPU: 12 wątków logicznych, test.png, imgsz 640, 5 rozgrzewek + 30 pomiarów.

| miara | V1 | V2a | V2b |
|---|---:|---:|---:|
| Recall głowy ChokePoint dzień P1 | 95.8% | 90.2% | 99.8% |
| dzień P2 | 82.3% | 83.1% | 99.7% |
| noc P1 | 18.0% | 7.3% | 52.4% |
| noc P2 | 27.4% | 33.1% | 91.3% |
| Fałszywe głowy / pusta klatka | 0.007 | 0.000 | 0.056 |
| Czytelne wycinki dzień P1 | 81.6% | 82.4% | 85.8% |
| dzień P2 | 64.9% | 68.6% | 77.6% |
| noc P1 | 17.2% | 7.1% | 48.8% |
| noc P2 | 20.4% | 26.6% | 70.8% |
| P głowy @0,45 (OI 1381) | 0.629 | 0.674 | 0.201 |
| R głowy @0,45 (OI 1381) | 0.396 | 0.409 | 0.753 |
| kl./s CPU (640 px) | 13.6 | 13.6 | 14.2 |
| AP50 głowy (OI 1381) | 0.466 | 0.518 | 0.353 |
| mAP50-95 (OI 1381) | 0.275 | 0.299 | 0.180 |

## Wnioski

- `nowa_walidacja` (val zbioru train12k = oficjalny podział validation Open Images) nie nadaje się do porównania: V1 i V2a były uczone na zdjęciach z tego podziału (V1 ma tam mAP50 0,93). Pominięto.
- Miary Open Images (mAP, AP50, P głowy) zaniżają V2b: wiele zdjęć OI ma oznaczoną tylko jedną klasę, więc poprawnie wykryte, nieoznaczone głowy liczą się jako fałszywe. Na podzbiorze z obiema klasami V2b ma najwyższe AP50 głowy (0,691 wobec 0,553 V2a i 0,496 V1).
- W miarach aplikacji (ChokePoint) V2b wygrywa wyraźnie: recall głowy w dzień 99,7–99,8% (V1 82–96%), w nocy 52% / 91% (V1 18% / 27%), bez dotrenowania na noc. Czytelnych wycinków jest więcej w każdym wariancie.
- Koszt: 0,056 fałszywej głowy na pustą klatkę (V1 0,007). W aplikacji incydent wymaga ruchu i kilku kolejnych podejrzanych klatek (profil 3: 8), więc pojedyncze fałszywe głowy rzadko dadzą alarm. Warto to jednak sprawdzić w teście całego systemu.
- Szybkość na CPU bez różnic (ok. 14 kl./s, ta sama architektura).
- Rekomendacja: przepis V2b (podział train, tylko zdjęcia z obiema klasami) jest lepszy dla Guardiana, więc warto uczyć resztę modeli tym przepisem (najlepiej na pełnym zbiorze 12 000 z DOWNLOAD_FACTOR = 4).
