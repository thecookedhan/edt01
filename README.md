# System monitorowania opinii

## Dane 

Zdecydowałyśmy się na wykorzystanie otwartego, polskojęzycznego korpusu opinii konsumenckich **PolEmo 2.0**. Zbiór ten został opracowany przez konsorcjum naukowe (co to wgl znaczy???) CLARIN-PL i zawiera **8 216** ręcznie annotowanych recenzji (łącznie 57 466 zdań, 197 046 pojedynczych annotacji) pochodzących z czterech domen:

1) medycyna
2) hotele
3) produkty
4) uczelnie (HA HA HA)

Przy czym około 85% danych stanowią opinie medyczne i hotelowe.

Każda opinia jest oznaczona w schemacie czteroklasowym:

1) ```plus``` (pozytywna)
2) ```minus``` (negatywna)
3) ```zero``` (neutralna)
4) ```amb``` (niejednoznaczna bądź mieszana)

Zbiór ten szczęśliwym trafem posiada gotowy, standaryzowany podział na pozbiory:
- treningowy: 6 573 opinii
- walidacyjny: 823 opinie
- testowy: 820 opinii

Rozkład klas jest umiarkowanie niezbalansowany (ale przynajmniej oddaje charakter Polaków):
1) ```plus```: 27,8%
2) ```minus```: 37,6%
3) ```zero```: 14,8%
4) ```amb```: 19,9%

W związku z powyższym jako główną metrykę ewaluacji, poza dokładnością, wykorzystalyśmy macro-f1 (wiele klas), która trkatuje wszystkie cztery klasy równorzędnie :)

## Porównanie

Zanim przejdziemy do pełnoprawnego treningu, zrobiłyśmy jeszcze prosty baseline, żeby mieć punkt odniesienia dla bardziej złożonych i kosztownych obliczeniowo modeli językowych. Pozwala nam to oczywiście również ocenić czy pipeline wczytywania danych, podziału na zbiory i liczenia metryk działa poprawnie (bez wycieku danych czy błędów w etykietach). No i przede wszystkim pokazuje ile faktycznie wnosi bardziej zaawansowany model względem prostego klasyfikatora, tj. czy wgl jest sens jego użycia, czy wzrost jakości uzasadnia wyższe zużycie pamięci VRAM i dłuższy czas wykonania.

Jako baseline wykorzystałyśmy TF-IDF z regresją logistyczną, ponieważ nie wymaga GPU ani długiego strojenia hiperparametrów, a dobrze radzi sobie z wysokowymiarową i rzadką reprezentacją słownictwa (w tym n-gramów). Przy okazji pozwoliło nam to również na zastosowanie równoważenia wag klas, co przy wspomnianym wcześniej nierównym ich rozkładzie w zbiorze jest jak najbardziej wskazane :)

Jeśli chodzi o samo wykonanie, to dane ze zbioru podzieliłyśmy zgodnie z oficjalnym podziałem, a teksty zamieniłyśmy na wektory TF-IDF (z uwzględnieniem unigramów i bigramów/ograniczeniem słownika). Następnie wytrenowałyśmy klasyfikator regresji logistycznej.

Poniżej wyniki tego baseline-u:

<img width="518" height="535" alt="image" src="https://github.com/user-attachments/assets/50954d3f-775e-45e9-8ce7-b925bc684ca4" />

Jak widać, na zbiorze testowym model osiągnął dokładność bliską 80% oraz macro-f1 około 0,78. Natomiast rozbicie na poszczególne klasy pokazuje wyraźne różnice w trudności zadania, gdzie najtrudniejsza dla modelu jest klasa mieszana/niejednoznaczna. Jest to dobry punkt wyjścia dla pełnoprawnego modelu językowego, tj. zobaczymy jak on sobie poradzi z tym ciężkim przypadkiem :))

## Trening modelu

- PLLuM 4B Chat i QLoRA

## Działanie

- prosta apka w streamlit do wizualek i done
