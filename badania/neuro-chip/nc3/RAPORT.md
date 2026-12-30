# NC3 · Czy szybka sieć pamięta imię?

**Pamięć KV przeszła zapisane progi średnio, ale wynik zależał od startu treningu.** Przy 8192 znakach przerwy trzy osobne treningi dały **50,0%, 12,5% i 97,9%**. Pamięć Hebba pozostała na poziomie zgadywania. Nie ma podstaw do ogólnego wniosku, że ten model wygrywa z transformerami.

## Trafność wyboru imienia

W każdej kolumnie podaję procent poprawnych odpowiedzi i odchylenie standardowe między trzema treningami w punktach procentowych. Po usunięciu faktu każda metoda uzyskała 12,5% na każdym dystansie.

| Metoda | 128 | 512 | 2048 | 8192 znaków |
|---|---:|---:|---:|---:|
| MLP bez pamięci | 12,5 ± 0 | 12,5 ± 0 | 12,5 ± 0 | 12,5 ± 0 |
| Transformer 32 | 12,5 ± 0 | 12,5 ± 0 | 12,5 ± 0 | 12,5 ± 0 |
| Transformer z pełną uwagą | 28,8 ± 28,3 | 25,7 ± 22,4 | 13,9 ± 2,4 | 12,5 ± 0 |
| MLP + Hebb | 13,0 ± 0,5 | 12,5 ± 0 | 12,7 ± 0,3 | 12,5 ± 0 |
| **MLP + KV, k=1** | **54,0 ± 44,2** | **54,2 ± 43,9** | **53,8 ± 43,4** | **53,5 ± 42,8** |
| KV, k=2 | 54,2 ± 43,9 | 54,2 ± 43,9 | 53,8 ± 43,4 | 53,5 ± 42,8 |
| KV, k=3 | 54,2 ± 43,9 | 54,2 ± 43,9 | 53,8 ± 43,4 | 53,5 ± 42,8 |
| KV, k=4 | 54,2 ± 43,9 | 54,2 ± 43,9 | 53,8 ± 43,4 | 53,5 ± 42,8 |

Na każdym z 24 fragmentów tła podmieniałem wyłącznie X w „my name is X ” i pytałem „what is my name ”. Odległość oznacza liczbę znaków wypełnienia. Wybór spośród ośmiu znanych imion, po 192 pytania na dystans i start. W wariancie bez faktu identycznemu pytaniu przypadały kolejno wszystkie etykiety, więc 12,5% wynika też z konstrukcji testu. To **jeden nadzorowany fakt**. Nie sprawdzałem swobodnej rozmowy, nowych imion ani wielu niezależnych powiązań.

## Jakość tekstu i czas RTX 5090

BPC oznacza bity na znak, mniej znaczy lepiej. Czas w µs na znak. Kolumna „Blok” obejmuje cały tekst długości 8192 od zera, podzielony przez liczbę znaków. „Krok” to jedna prognoza z gotową historią na pozycji 8192. Trening obejmuje oba zadania. Czasy dotyczą współdzielonej karty.

| Model | BPC ± odch. | Trening | Blok | Krok |
|---|---:|---:|---:|---:|
| MLP | 2,3520 ± 0,0044 | 0,125 | 0,045 | 23,8 |
| Transformer 32 | 2,2865 ± 0,0072 | 0,280 | 0,089 | 100,1 |
| Transformer z pełną uwagą | 4,7386 ± 0,1216 | 0,298 | 0,704 | 2352,4 |
| MLP + Hebb | 2,3562 ± 0,0156 | 0,247 | 0,372 | 41,7 |
| MLP + KV, k=1 | 2,3363 ± 0,0009 | 0,240 | 0,599 | 114,1 |
| KV, k=2 | 2,3363 ± 0,0010 | 0,240 | 0,563 | 113,8 |
| KV, k=3 | 2,3362 ± 0,0010 | 0,240 | 0,613 | 119,9 |
| KV, k=4 | 2,3362 ± 0,0010 | 0,240 | 0,560 | 108,9 |

**Ważna kontrola czasu.** W pierwszej implementacji transformera dopisywanie do historii kopiowało całe tablice. W dodatkowym pomiarze z gotowym buforem i obliczeniami uwagi dla jednego zapytania transformer potrzebował 126,9 ± 6,8 µs. KV po uproszczeniu wyboru najlepszego wpisu i zapisaniu wag bramki potrzebował 43,7 ± 3,1 µs. To **2,91×** na korzyść KV. Pierwotne 20,6× zawyża korzyść architektury. W obu wersjach na sprawdzonym kroku największa zmiana prawdopodobieństwa była mniejsza niż 0,000002.

**Ważna kontrola jakości.** Pełny transformer trenował na 512 znakach. Przy zerowaniu stanu co 512 znaków ten sam tekst kosztował go **2,232 BPC** wobec 2,341 dla KV. Na blokach 8192 jego wynik pogorszył się do 4,739. Test powyżej 512 mierzy zdolność wyjścia poza długość treningową. Nie jest porównaniem z transformerem trenowanym na 8192 znakach. Również krótki transformer lepiej od KV przewidywał zwykły tekst.

## Werdykt według PLAN.md

- **KV, k=1 spełnia progi na średnich.** Zysk nad MLP wyniósł 41,3 i 41,0 pkt proc. na obu dalekich dystansach przy wymaganych 20. BPC spadło o 0,016 przy dopuszczalnym wzroście o 0,020. Kryterium względem długiego transformera także zaliczone, nawet po poprawie szybkości. Względem krótkiego transformera strata 0,050 BPC przekracza taki sam limit. Większe k nie dało istotnej praktycznie poprawy.
- **Hebb odpada.** BPC pozostało w limicie, lecz przy 8192 nie było zysku w odtwarzaniu imienia.
- **Ryzyko niestabilności.** Na 8192 znakach kolejne starty KV bezbłędnie obsłużyły wszystkie osiem zamian imienia na 0, 0 i 20 spośród 24 teł. Wybrany wpis obejmował fragment imienia w 38%, 0% i 98% przypadków. Dodatkowe zdanie „her name is Y ” w środku tekstu obniżyło średnią trafność z 53,5% do 43,2%. Te kontrole dodano po teście. Priorytetem jest stabilne uczenie wyszukiwania i rozdzielanie faktów dotyczących różnych osób.

## Model energii chipa

Szacunki w µJ na znak z gotową historią oraz na znak treningowy w różniczkowalnej wersji z blokami 512. To hipotetyczny układ hybrydowy z lokalną pamięcią. **Brak fizycznego pomiaru.** Wartości są scenariuszem kosztów gęstych operacji. Te warianty NC2 nie generują zdarzeń 0/1 w warstwach ukrytych.

| Model | Krok 128 | Krok 512 | Krok 2048 | Krok 8192 | Trening |
|---|---:|---:|---:|---:|---:|
| MLP | 5,28 | 5,28 | 5,28 | 5,28 | 15,58 |
| Transformer 32 | 5,42 | 5,42 | 5,42 | 5,42 | 15,89 |
| Transformer z pełną uwagą | 6,09 | 8,77 | 19,48 | 62,32 | 20,91 |
| Hebb | 5,36 | 5,36 | 5,36 | 5,36 | 16,52 |
| KV, k=1 | 5,38 | 5,47 | 5,81 | 7,20 | 16,52 |
| KV, k=2 | 5,38 | 5,47 | 5,83 | 7,26 | 16,52 |
| KV, k=3 | 5,38 | 5,47 | 5,84 | 7,32 | 16,52 |
| KV, k=4 | 5,38 | 5,48 | 5,86 | 7,38 | 16,52 |

KV wciąż sprawdza wszystkie klucze. Koszt rośnie wraz z historią, nawet dla k=1. Przy 8192 pozycjach stan Hebba zajmuje 1 KiB, zewnętrzna pamięć KV 1,03125 MiB, a historia pełnej uwagi dwóch warstw 16 MiB w FP32. To sam stan pamięci, bez wag i buforów. Szacunek treningu jest szczególnie niepewny. Założenia, źródła i instrukcja odtworzenia są w README.md.
