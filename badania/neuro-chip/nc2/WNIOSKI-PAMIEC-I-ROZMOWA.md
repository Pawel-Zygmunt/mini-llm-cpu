# NC2 · Pamięć, długi kontekst i rozmowa

30 grudnia 2026 · Wnioski po treningu i próbie rozmowy

**Zachowajmy szybką sieć jako punkt odniesienia. Przy przewidywaniu kolejnego znaku widzi najwyżej ostatnie 32 znaki. Nie ma pamięci wcześniejszej rozmowy.** W próbie z imieniem nie potrafiła odpowiedzieć na pytanie nawet wtedy, gdy imię było jeszcze w zasięgu.

## Co sprawdziliśmy

Badany model to pojedyncza sieć NC2 `one` z 408 307 parametrami. Uczyła się przewidywać kolejne znaki angielskiego tekstu Tiny Shakespeare. Po uproszczeniu tekstu alfabet obejmował 26 liter i spację. Model nie przechodził treningu odpowiadania na pytania.

1. **Granica pamięci.** Dla par ciągów różniących się pierwszą literą i mających 32, 128, 1024 lub 4096 identycznych znaków na końcu model zwracał dokładnie ten sam rozkład prawdopodobieństw następnego znaku. Najdłuższa wiadomość miała 4097 znaków. Kod potwierdza przyczynę. Każda prognoza korzysta z ruchomego okna 32 znaków, bez osobnego stanu pamięci.
2. **Próba rozmowy.** Po `my name is alice what is my name ` sieć zaczęła od `it is the common the seat the stranger`. Zamiana Alice na James zmieniła przewidywania, ale w obu przypadkach odpowiedź była błędna. Po wstawieniu `please remember this for later` między przedstawienie się i pytanie obie wersje wygenerowały identyczne 65 znaków przy wyborze najbardziej prawdopodobnego znaku w każdym kroku.
3. **Wniosek projektowy.** Trzeba oceniać osobno dostęp do wcześniejszej informacji oraz umiejętność użycia jej w odpowiedzi. Samo wydłużenie okna nie gwarantuje swobodnej rozmowy.

## Gdzie była przewaga nad transformerem

Przy kontekście do 32 znaków i podobnej liczbie parametrów pojedyncza sieć uczyła się 2,17× szybciej i obliczała prognozę jednego znaku 4,04× szybciej. Oba modele trafiły pierwszy wybór w około 51,64% przypadków. Transformer lepiej oceniał prawdopodobieństwa znaków, uzyskując 2,261 wobec 2,292 bitu na znak. Mniej znaczy lepiej.

To wynik dla krótkiego kontekstu na współdzielonym RTX 5090. Nie ustaliliśmy przewagi energetycznej ani szybkości przy dłuższej historii. Transformer porównawczy również trenowaliśmy na blokach 32 znaków. Próba z imionami dotyczyła wyłącznie modelu `one`.

## Hipoteza na kolejny eksperyment

Połączyć szybką sieć z **pamięcią Hebba z zanikiem**, która aktualizuje skojarzenia w trakcie czytania i stopniowo osłabia starsze ślady. Celem jest zachowanie informacji poza oknem 32 znaków bez ciągłego poszerzania warstwy wejściowej. W obecnej architekturze zwiększenie okna z 32 do 8192 znaków przy tej samej szerokości zwiększyłoby liczbę wag pierwszej warstwy 256 razy. To wyliczenie dla jednej warstwy, nie pomiar czasu.

**Proponowany test, jeszcze niewykonany.** Porównać obecną sieć, wariant z pamięcią i transformer na kontekstach 128, 512, 2048 i 8192 znaków. Przy każdym dystansie zmieniać tylko odległy fakt, zachowując identyczną końcówkę. Sprawdzić odtwarzanie imion i innych faktów, poprawianie nieaktualnych informacji, jakość języka, czas na znak i zajętą pamięć. Osobno ocenić dialog po treningu na pytaniach i odpowiedziach. Przed treningiem zapisać progi sukcesu.

## Materiały do odtworzenia

- [Raport NC2](NC2.html) i [wyniki pomiarów](results/comparison.csv)
- [Kod sieci](nc2.py), klasa `Branch`, stała `T=32`
- [Wagi użyte w próbie rozmowy](results/one.pt), ziarno 0, pięć przejść po materiale
