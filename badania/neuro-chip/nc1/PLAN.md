# NC1. Protokół przed uruchomieniem
Zamrożony przed treningiem i testem. Suma SHA-256 w PLAN.sha256. Brak strojenia po teście.

## Hipotezy
Jednostka to jeden przykład lub jeden następny znak. Jeden krok uczenia online B=1 obejmuje predykcję, błąd i aktualizację obu warstw. Porównuję średnie arytmetyczne z 3 inicjalizacji (0,1,2), ilorazy ze średnich, oddzielnie na obu zadaniach.

* Q. Cyfry co najmniej 85% i strata względem gradientu do 2 punktów procentowych. Tekst co najmniej 25% trafień, strata do 2 punktów oraz do 0,10 bitu/znak więcej niż gradient.
* I. Q i co najmniej 10 razy mniej energii na predykcję względem RTX 5090 B=1.
* U. Q i co najmniej 5 razy mniej energii na pełny krok uczenia względem RTX 5090 B=1.
* T. Q i co najmniej 2 razy krótszy czas osobno dla obu faz względem RTX 5090 B=1.
* R. Warunek mocny dla przewagi energetycznej. I i U muszą utrzymać się również przy 1,8 W płyty zamiast 0,1 W chipa, a w porównaniu z gęstym akceleratorem z lokalną pamięcią (model) oszczędność musi wynosić co najmniej 2 razy w obu fazach. Przy braku R na dowolnym zadaniu odrzucam ogólną tezę o przewadze. Przy braku Q odrzucam zastosowanie na tym zadaniu niezależnie od oszczędności. Bez fizycznego pomiaru chipa wynik dodatni jest tylko prognozą.

## Metoda
UCI Optdigits, oficjalny podział autorów, próg pikseli >=8. Tiny Shakespeare, tylko a-z i spacja, ciągi innych znaków zastępuję pojedynczą spacją. Pierwsze 24 004 i ostatnie 5004 znaki osobno, kontekst czterech znaków. Kolejność tasowana identycznie dla obu metod w każdej epoce. 6 epok cyfr i 2 tekstu. Ukryte 128 neuronów progowych (4 rdzenie), wyjście liniowe softmax. Wejście ma dodatkowe stałe 1, wyjście też. Zero stanu między przykładami. FP32 dla obu. Lokalne uczenie z ustaloną losową projekcją błędu i śladem aktywnego wejścia razy okno progowe. GPU z pełnym gradientem zastępczym przez te same progi. SGD, odpowiednio dla cyfr i tekstu η ukryte 0,012 i 0,018, wyjście 0,025 i 0,035. Inicjalizacja w kodzie. Bez wyboru najlepszego punktu.

GPU główne porównanie przez licznik energii urządzenia i czas ciągłej serii po rozgrzewce z danymi w pamięci, CUDA Graph. Przy braku licznika całkowanie mocy albo jawnie przybliżony model. Osobno kontrola przepustowości B=64 i model gęsty. Symulator sumuje zdarzenia, pamięć, przesył i moc razy czas. Koszty bazowe Loihi 2 7,8 pJ i 0,66 ns na synapsę, 56 pJ i 4,4 ns na neuron. Zakładam 120 pJ i 4 ns na modyfikację synapsy, pełne rozliczenie operacji pomocniczych, 0,1 W bazowo. Model akceleratora przy tych samych cenach pamięci, mocy bazowej i arytmetyki, 64 MAC/ns oraz 128 B/ns. Parametry i źródła w raporcie. To mały test mechanizmu i osobny rachunek dla etapu 11, bez przenoszenia jego jakości na tę sieć.
