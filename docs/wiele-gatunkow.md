# Więcej gatunków i kilka ptaków naraz

> **Stan (2026-12-24):** kod, demo i testy są gotowe. **Nie ma jeszcze modelu wytrenowanego na
> prawdziwych nagraniach ani żadnych wyników**: potrzebne są klucz xeno-canto, pobranie audio i GPU.

## Co się zmienia

| | Tryb dotychczasowy | Tryb wielogatunkowy |
|---|---|---|
| Odpowiedź | jeden gatunek z listy (top-3) | każdy gatunek powyżej swojego progu, także żaden |
| Prawdopodobieństwa | softmax, sumują się do 100% | sigmoid, niezależne dla każdego gatunku |
| Dane treningowe | okna z jednym gatunkiem | te same okna i mieszanki 2–3 gatunków |
| Wynik nagrania | średnia po oknach | średnia z 2 najlepszych okien gatunku |

Dotychczasowe modele, komendy i `configs/species.yaml` działają bez zmian. Zapisany run pamięta
własną listę gatunków, więc model 12-gatunkowy działa także przy rozszerzonym configu.

## Proponowana lista gatunków

`configs/species-extended.yaml` zawiera 12 obecnych gatunków i 12 nowych: kapturka, gajówka,
grzywacz, sierpówka, kwiczoł (*Turdus pilaris*), szpak, kopciuszek, strzyżyk, kowalik, trznadel,
sroka, dzięcioł duży. To pospolite ptaki ogrodów, parków i lasów. Doszły dwie nowe pary mylące:
kapturka–gajówka i grzywacz–sierpówka.

To propozycja. Listę można dowolnie zmienić przed treningiem. **Liczby nagrań nowych gatunków nie
zostały sprawdzone**, dlatego zacznij od kroku 1 i zamień gatunki, które mają mniej niż 50 nagrań.

## Jak uruchomić (PowerShell)

Osobny katalog danych chroni obecny podział i wyniki. Skopiowanie `raw` i katalogu nagrań pozwala
nie pobierać ponownie 12 obecnych gatunków.

```powershell
# 1. Liczba nagrań każdego gatunku (wymaga klucza w .env)
python scripts/probe_api.py --live --species-config configs/species-extended.yaml

# 2. Dane
robocopy data\raw data\extended\raw /E
copy data\catalog.jsonl data\extended\
$opt = "--species-config","configs/species-extended.yaml","--data-dir","data/extended"
bird_recognizer @opt data catalog
bird_recognizer @opt data download
bird_recognizer @opt data split
python scripts/check_leakage.py --data-dir data/extended
bird_recognizer @opt prep cache
bird_recognizer @opt prep mix

# 3. Trening, ocena, demo
bird_recognizer @opt train multilabel                    # albo --backbone crnn
bird_recognizer @opt eval --run RUN --split test
bird_recognizer @opt demo --run RUN
```

Mieszanki dla okna 3 s zajmują około 0,6 MB na nagranie. Kilka gatunków naraz można też trenować na
obecnych 12 gatunkach, bez nowych danych: pomiń `@opt` i kroki pobierania.

## Jak powstają mieszanki

- Okna różnych gatunków są sumowane jako dźwięk, a dopiero potem zamieniane na spektrogram. Kolejny
  ptak jest cichszy od pierwszego o 0–10 dB. Spektrogramów z cache nie da się poprawnie zmieszać,
  bo po normalizacji nie zawierają już informacji o głośności.
- Składniki mieszanki pochodzą zawsze z tego samego podziału, więc nagrywający nie przeciekają
  między treningiem a testem.
- Gatunki z pola `also` słychać w nagraniu, ale nie wiadomo kiedy. Trening i metryki pomijają je
  w tych oknach, zamiast traktować je jako nieobecne.

Ustawienia są w sekcji `multilabel` w `configs/default.yaml`. Po zmianie sposobu mieszania program
poprosi o ponowne `prep mix`.

## Jak czytać wyniki

- **nagrania:** prawdziwe nagrania, w których pewny jest tylko główny gatunek. Ptak, którego
  nagrywający nie wpisał do `also`, liczy się jako fałszywy alarm, nawet jeśli naprawdę go słychać.
- **gatunki w tle (`also`):** jaką część wpisanych gatunków tła wykrył model. To jedyny pomiar na
  prawdziwych nakładających się głosach, ale ptak w tle bywa ledwo słyszalny.
- **mieszanki:** sztuczne, ze znanym pełnym zestawem gatunków. Wynik będzie zwykle lepszy niż
  w terenie.
- Progi są dobierane na walidacji, osobno dla każdego gatunku.
- Nie porównuj tych liczb z tabelą ablacji: to inne zadanie, a przy 24 gatunkach także inny zbiór
  testowy. Dlatego kolumny macro-F1 w `runs/index.csv` zostają dla tych runów puste.

`aggregate`, `error-analysis` i `eval --split own` zakładają jeden gatunek na nagranie, więc dla
runu wielogatunkowego kończą się czytelnym błędem.
