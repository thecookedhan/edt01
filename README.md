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

Do zadania zamkniętej klasyfikacji sentymentu w 4 klasach (wg zbioru) wybrałyśmy dedykowany polski model enkoderowy HerBERT. Jego trening przeprowadziłyśmy na pełnym zbiorze treningowym PolEmo 2.0, z walidacją i finalną ewaluacją na odpowiednich podzbiorach, przy zachowaniu identycznego mapowania etykiet jak w baseline :) Jeśli chodzi o konfigurację treningu, wstępnie przyjęłyśmy takie parametry:

- maksymalna długość sekwencji = 192 tokeny (ze względu na limit VRAM)
- współczynnik uczenia = 2e-5
- efektywny batch size = 16
- liczba epok = 3

Poniżej wyniki po treningu tego modelu:

<img width="490" height="155" alt="image" src="https://github.com/user-attachments/assets/5d4802f3-a889-41df-8eff-7134ca4e80f2" />
<img width="320" height="42" alt="image" src="https://github.com/user-attachments/assets/7521a64a-2fde-4a21-94ab-95f00e6c9ae1" />

Oraz porównanie z baselinem :)

<img width="712" height="117" alt="image" src="https://github.com/user-attachments/assets/3a36cad8-78ee-4136-8f20-7c22b3a04e57" />

Jak widać dostrojony HerBERT wyraźnie przewyższa baseline. Dokładność wzrosła tu aż o około 10 punktów procentowych. Co istotne, największą poprawę widzimy dla klasy niejednoznacznej (która dla baseline stanowiła spory problem).

## Aplikacja

### Pobieranie opinii z Inernetu

Do testowania modelu w warunkach "zbliżonych do produkcyjnych" (po prostu zgodnie z instrukcją, zaciągając dane z Internetu) wykorzystałyśmy TouTube Data API v3 (konkretnie pobieranie komentarzy pod polskimi materiałami recenzenckimi np. dotyczącymi hoteli, technologii, etc.). Jest to o tyle wygodne, że mamy oficjalny endpoint JSON bez scrapowania HTML i omijania zabezpieczeń antybotowych xDDD Pozwala nam to na weyfikację, jak model dostrojony na zbiorze PolEmo 2.0 zachowuje się na nieformalnym, współczesnym języku internetowym (skróty, mowa potoczna, ironia, brak interpunkcji, itd.). Jedynym minusem może tu być niepełne dopasowanie dziedziny, bo jak wspominałyśmy PolEmo 2.0 pochodzi z recenzji domenowych, no a komentarze na YouTube często oceniają samego twórce, montaż lub ranking, a nie usługę czy produkt (dlatego rozważamy jeszcze trening na innym zbirze i testy na innych danych). Ponadto na YouTube jest dużo trolli :(( Część komentarzy to żarty, creepypasty, spam i inne takie co znacznie podnosi udział klas ```zero/amb``` lub wgl obniża trafność względem czystych recenzji.

### Interfejs graficzny

JARVIS (tak tak, żywcem ukradzione z Marvela no i co) to lokalna apka webowa (backend FastAPI + front w czystym HTML/CSS/JS). Zaprojektowana z naciskiem na prostą obsługę (głównie przyciski, bez wpisywania niczego dosłownie) i czytelny podgląd działania modelu na żywo z możliwością zatrzymania strumienia. Mamy tu właściwie trzy warstwy:

1) warstwa danych (```fetcher.py```), która wyszukuje filmy po haśle lub parsuje po ID/linkach i pobiera komentarze z zachowaniem limitu i kolejności (nowe/trafne)
2) backend (```server.py```), który udsotępnia endpointy, ładuje model, liczy softmax po 4 klasach i zwraca etykiety wraz z pewnością
3) interfejs (```index.html```), który oferuje szybkie przyciski tematów, karty KPI, pasek proporcji nastrojów, filtorwanie po klasie i frazie, a także eksport wyników do ```.csv```

<img width="1885" height="862" alt="Zrzut ekranu 2026-12-30 122150" src="https://github.com/user-attachments/assets/f3a1734a-f0a5-4ddb-a196-3fa926886b7e" />

## Uruchamianie

Klonowanie repozytorium:
```
git clone https://github.com/thecookedhan/edt01
```

W głównym folderze projektu wykonać:
```
python -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

Finalny model znajduje się tutaj (stąd go też bierze aplikacja): https://huggingface.co/thecookedhan/herbert-polemo-out

<img width="1422" height="136" alt="image" src="https://github.com/user-attachments/assets/b777eace-f3dc-4071-90fd-768b4248de0d" />

Jak widać, język polski nie jest taki prosty (ani dla modelu ani dla Polaka) xD

