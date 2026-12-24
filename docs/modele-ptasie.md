# Gotowe modele ptasie (decyzja D12)

Zamiast uczyć sieć od zera, bierzemy gotowy model ptasi, zamrażamy go i uczymy tylko mały
klasyfikator (regresję logistyczną) na jego cechach. Okna, bramka ciszy, filtr i podział
train/val/test są te same co w pozostałych runach, więc wynik trafia do tej samej tabeli.

## Uruchomienie

```bash
pip install -r requirements-embeddings.txt      # po zwykłym requirements.txt
bird_recognizer embeddings build                # cechy dla okien z data/cache; wznawialne
bird_recognizer embeddings train                # klasyfikator, metryki, wpis w runs/index.csv
bird_recognizer eval --run RUN_CNN --split test # jeśli run CNN nie ma jeszcze eval_test/
bird_recognizer embeddings compare --runs RUN_BIRDNET RUN_CNN
bird_recognizer embeddings predict --run RUN_BIRDNET nagranie.wav
```

- Potrzebne są `data/raw`, `data/cache` i `data/splits.json`. Cechy trafiają do `data/embeddings/`.
- Pierwsze uruchomienie pobiera wagi (345 MB) z Zenodo. Pakiet `birdnet` sprawdza ich SHA-256.
- Czas: na 4 rdzeniach CPU zmierzono ok. 28 okien/s, czyli **ok. 1,5 h na 131 900 okien** projektu.
  `--device cuda` wymaga dodatkowo pakietu `onnxruntime-gpu`; tej ścieżki nie testowano.
- Siła regularyzacji `C` jest wybierana na walidacji (`embeddings:` w `configs/default.yaml`).
- Demo jeszcze nie używa tego modelu; dla pojedynczych plików jest `embeddings predict`.

## Licencje (sprawdzone 2026-12-24)

| Model | Kod | Wagi | Wniosek |
|---|---|---|---|
| **BirdNET 3.0** (wybrany) | MIT ([pakiet `birdnet`](https://github.com/birdnet-team/birdnet)) | Apache 2.0 + [zasady użycia](https://github.com/birdnet-team/model-converter/blob/main/ACCEPTABLE_USE.md) ([Zenodo](https://zenodo.org/records/24362980)) | można używać i rozpowszechniać |
| BirdNET 2.4 | MIT | CC BY-NC-SA 4.0 ([README](https://github.com/birdnet-team/birdnet#license)) | tylko niekomercyjnie |
| Perch v2 (Google) | – | kopie na Hugging Face podają [Apache 2.0](https://huggingface.co/tphakala/Perch-v2-Models), inna [MIT](https://huggingface.co/sammlapp/Perch_v2_headless) | licencji nie potwierdzono u źródła (strona Kaggle była niedostępna) |

BirdNET 3.0 wybrano, bo ma jasną licencję, działa bez TensorFlow i przyjmuje dokładnie okna
projektu: 3 s przy 32 kHz. Perch v2 wymaga TensorFlow i okien 5 s.

- Zasady użycia BirdNET 3.0 zabraniają m.in. szkodzenia dzikim zwierzętom i ukrytej inwigilacji ludzi.
  Własnej aplikacji nie wolno nazwać tak, by sugerowała poparcie autorów BirdNET.
- Repozytorium deweloperskie `birdnet-V3.0-dev` podaje dla wersji podglądowych CC BY-SA 4.0. Dla
  użytego tu wydania 3.0.1 wiążący jest rekord na Zenodo (Apache 2.0).
- Sam klasyfikator powstaje z nagrań xeno-canto (głównie CC BY-NC), więc jak pozostałe modele
  projektu traktujemy go jako niekomercyjny.

## Czy wynik testowy jest uczciwy?

**Nie w pełni.** BirdNET 3.0 uczył się m.in. na xeno-canto pobranym
[do 6 stycznia 2026](https://zenodo.org/records/24362980), a nasz test też pochodzi z xeno-canto.
Model mógł więc widzieć te same nagrania razem z poprawną nazwą gatunku. Podział według
nagrywających chroni przed wyciekiem tylko nasz klasyfikator, nie cechy BirdNET. Perch v2 ma ten
sam problem ([dane z marca 2025](https://arxiv.org/html/2508.04665v1)).

Dlatego `embeddings compare` liczy metryki osobno dla nagrań **dodanych do xeno-canto po
6 stycznia 2026** (pole `uploaded` w katalogu). Tych plików BirdNET nie mógł znać z xeno-canto.

- Do wniosków używaj wiersza „nowsze niż dane BirdNET” i porównuj w nim BirdNET z CNN.
- Podaj `n`. Przy kilkunastu nagraniach wynik jest tylko wskazówką.
- Macro-F1 liczy się po gatunkach obecnych w danej części, więc porównuj runy w tym samym wierszu,
  a nie wiersze między sobą.
- Pełne rozwiązanie to własne nagrania, których nie ma w żadnym publicznym zbiorze.

## Co już sprawdzono

**Na danych projektu nie ma jeszcze wyniku**: `data/` jest poza repo. Całą ścieżkę (podział, cache,
cechy, trening, porównanie, `predict`) uruchomiono 2026-12-24 na prawdziwym BirdNET 3.0
i publicznym zbiorze [WABAD](https://zenodo.org/records/20513304) (CC BY 4.0): nagraniach
z rejestratorów terenowych opisanych przez ekspertów.

Wzięto z niego fragmenty po 3 s, w których odzywa się tylko jeden z naszych gatunków, i podzielono je
kodem projektu według stanowisk: 6 stanowisk w train, 7 w val, 12 w test. Test to **342 nagrania
i 11 gatunków** (mazurka brak). Jeden seed.

| Model | Na czym uczony | macro-F1 | top-1 |
|---|---|---|---|
| BirdNET 3.0 + klasyfikator | cechy zamrożone, klasyfikator na train z WABAD | **0,698** | **0,781** |
| MFCC + SVM (po poprawce, niżej) | ten sam train z WABAD | 0,144 | 0,199 |
| wbudowany CRNN-GRU 3 s | xeno-canto (projekt), bez WABAD | 0,298 | 0,322 |

Jak to czytać:

- MFCC i BirdNET miały te same dane treningowe, więc to porównanie jest równe. CRNN nie widział
  WABAD, a klasyfikator BirdNET tak (z innych stanowisk), więc ta różnica jest częściowo skutkiem
  dopasowania do nagrań terenowych.
- Kod MFCC + SVM z tego etapu liczy punktację bez standaryzacji cech (`MFCCBaseline.scores` woła
  `decision_function` samego klasyfikatora), przez co zwraca zawsze jeden gatunek (top-1 0,140).
  W tabeli jest wynik z punktacją liczoną przez cały pipeline. Poprawka jest w PR 5.
- Tych liczb nie wolno zestawiać z tabelą w `docs/experiments.md`: to inne nagrania.
- Autorzy BirdNET używają WABAD do oceny modelu, a nie wymieniają go wśród źródeł treningu. Nie
  sprawdzono, czy pojedyncze nagrania nie trafiły tam inną drogą.
