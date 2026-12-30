# NC2 · jedna sieć, wiele gałęzi i transformer

**[Wnioski o pamięci i rozmowie](WNIOSKI-PAMIEC-I-ROZMOWA.md)** obejmują test granicy 32 znaków, próbę z imionami i proponowane porównanie z pamięcią Hebba.

Otwórz plik NC2.html lokalnie. Podsumowanie liczb jest w results/comparison.csv. W każdym modelu 64 wiersze po 32 znaki dają 2048 pozycji na krok. `sec` to sekundy treningu. `step`, `step64`, `packed` to mikrosekundy na jedną prognozę, 64 prognozy równolegle i 2048 pozycji w 64 fragmentach. `acc` jest ułamkiem. `short` i `long` to bity na znak dla pozycji 1–8 i 25–32. W results/summary.json są też ilorazy i warunki oceny. W timing.json znajdują się surowe pomiary. W plikach *.pt zapisano stan wag z ziarna 0 dla każdego modelu po 5 epokach. Zestaw nie zawiera tekstu treningowego.

Weryfikacja podsumowania i ponowne utworzenie raportu wymaga tylko Pythona 3.10+ i załączonych wyników.

```sh
python3 analyze.py
python3 report.py
```

Powtórzenie całego eksperymentu wymaga Pythona z PyTorch CUDA i NumPy na Linuksie z GPU NVIDIA obsługującym BF16. Użyto RTX 5090, PyTorch 2.16.0+cu132. Użyj świeżego katalogu z kopiami plików py, PLAN.md, PLAN.sha256 i EXTRA.md. Skrypty pomijają istniejące ukończone przebiegi. Do treningu i pomiarów potrzebny jest tekst Tiny Shakespeare z publicznego repozytorium Karpathy'ego. Suma danych jest sprawdzana w nc2.py.

```sh
mkdir -p results
curl -fsSL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o input.txt
sha256sum -c PLAN.sha256
python3 nc2.py verify
python3 nc2.py train
python3 extra.py
python3 timing.py
python3 precision.py
python3 analyze.py
python3 report.py
```

Pomiędzy głównym testem i dodatkową serią liczba epok stała się argumentem z domyślną wartością 5. Powtórzenie transformera dało identyczne BPC na trzech ziarnach. Wstępna próba pomiaru czasu BF16 dla wag zaokrąglonych wykazała rozbieżność w modelu progowym. Wszystkie raportowane czasy predykcji dotyczą powtórki FP32. Porównanie BPC głównego treningu i kontroli FP32 podaje results/precision.json wraz z wynikami ziarna 0 w plikach MODEL_0.json. Parametry i czas sprzętowy są niezależnymi miarami.
