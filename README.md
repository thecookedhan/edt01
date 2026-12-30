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

- proste z TF-IDF z regresją logistyczną dla reliability

## Trening modelu

- PLLuM 4B Chat i QLoRA

## Działanie

- prosta apka w streamlit do wizualek i done
