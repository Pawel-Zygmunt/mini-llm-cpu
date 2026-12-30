# Milion małych sieci na RTX 5090

Wyniki są w `wyniki.csv`, pomiary w `verified.json`. Każda sieć NC1 prognozuje jeden znak na podstawie czterech znaków. Ma 128 neuronów progowych i 27 wyjść. Z przesunięciami to 109 × 128 + 129 × 27 = 17 435 wag. To mniejsza sieć niż imp_all3.

* `independent` oznacza tyle osobnych kompletów wag, ile sieci. Są to losowo zmienione warianty jednego wytrenowanego modelu. Pierwszych 20 wag wyjściowych zawiera też wzór bitowy numeru wariantu. Sprawdziłem jego unikalność we wszystkich wierszach. Każda sieć wykonuje jeden krok predykcji. Konteksty powtarzają się cyklicznie po 5000 przykładach. Dla każdej paczki sprawdzam normalizację wszystkich wyników i porównuję do 101 wybranych wyników z gęstą implementacją PyTorch.
* `shared` oznacza jedną sieć z wieloma wejściami. Ten sam kod czyta jeden zestaw wag.
* `train` oznacza 1024 osobne warianty FP32, każdy z własną aktualizacją obu macierzy metodą SGD. Porównuję pierwszą aktualizację trzech sieci z osobnym obliczeniem, sprawdzam zmiany wyjścia w każdej sieci. Test mierzy przepustowość, nie docelową trafność.
* `int8` oznacza 8-bitowe przechowywanie wag ze skalą na macierz. Sumowanie i prawdopodobieństwa używają FP32. Przy milionie wariantów same wagi zajmują 17,435 GB. W FP32 byłoby to 69,74 GB. Nie oceniałem wpływu kwantyzacji na trafność.

Specjalna funkcja GPU korzysta z czterech aktywnych wierszy wejścia i przesunięcia, łączy obie warstwy oraz softmax. Zapisuje rozkład prawdopodobieństw w pamięci karty. Nie uwzględnia przygotowania wag, kopiowania do CPU ani wyboru kolejnego znaku. GPU przetwarza paczkę grupami. Wymaga jednego procesu, a nie osobnego procesu na sieć.

Czas to mediana z pięciu serii, każda podzielona przez liczbę powtórzeń. Zawiera synchronizację i oczekiwanie na współdzielone GPU. Trzy inne procesy obliczeniowe działały na karcie w czasie testu. Wynik nie wyznacza granicy wolnej karty. Nie przypisuję kosztu energii jednej aplikacji. Największa przepustowość wśród zbadanych wariantów z własnymi wagami wyniosła 65,3 mln prognoz/s przy 4096 w FP32 i 144,3 mln/s przy 16 384 w INT8. Milion w jednej paczce osiągnął 91,1 mln/s.

Do powtórzenia użyj Linuxa z NVIDIA CUDA, PyTorch, NumPy i Triton. Wersje testowe są w JSON. Zostaw co najmniej 24 GB wolnej pamięci GPU dla największej paczki. Skrypt pomija przypadki bez zapasu 6 GB. Dane publiczne z [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) pobierze dołączony skrypt NC1, razem z nieużywanymi tu danymi cyfr.

```sh
sh fetch.sh
python parallel.py powtorka
```
