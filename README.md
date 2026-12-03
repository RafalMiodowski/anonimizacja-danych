# Synth-anon

Aplikacja do anonimizacji danych tabelarycznych. Na podstawie prawdziwych danych
tworzy dane syntetyczne trzema algorytmami z biblioteki SDV: Gaussian Copula,
CTGAN i TVAE. Następnie sprawdza, na ile dane syntetyczne przypominają prawdziwe
i czy chronią prywatność osób, których dotyczą.

Projekt powstał w ramach pracy inżynierskiej „Implementacja systemu do
anonimizacji danych przy użyciu algorytmów generowania danych syntetycznych”.

## Jak działa

Aplikacja to jedna strona w przeglądarce, podzielona na trzy karty. Kolejna karta
pojawia się dopiero po wykonaniu poprzedniego kroku.

1. Dane. Wczytujemy plik CSV. Aplikacja rozpoznaje typy kolumn i zaznacza te,
   po których można rozpoznać osobę, np. imię, PESEL albo numer klienta. Listę
   można zmienić. Po kliknięciu „Przygotuj dane” aplikacja usuwa wybrane kolumny,
   puste kolumny, puste wiersze i duplikaty, a potem dzieli dane na zbiór uczący
   i kontrolny.
2. Generowanie. Wybieramy algorytmy. Każdy uczy się na zbiorze uczącym i tworzy
   tyle samo nowych rekordów. Parametry domyślne można zmienić w sekcji
   „Parametry”.
3. Wyniki. Tabela porównuje algorytmy. Podobieństwo mierzą test
   Kołmogorowa-Smirnowa, test chi-kwadrat i różnica korelacji. Prywatność mierzą
   odległość do najbliższego rekordu (DCR), odsetek kopii i symulowany atak
   wnioskowania o przynależności (MIA). Pod tabelą można wybrać algorytm
   i zobaczyć wynik testu dla każdej kolumny.

Przycisk „Zacznij od nowa” czyści wczytany plik, ustawienia i wyniki.
Wszystkie wyniki zapisują się same w folderze `wyniki/`.

## Wymagania

Potrzebny jest Python 3.13. Obliczenia odbywają się na procesorze, karta
graficzna nie jest potrzebna. Zamiast instalacji można użyć Dockera (opis niżej).

## Instalacja

W folderze projektu:

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-dev.txt
```

Na Linuksie środowisko aktywujemy poleceniem `source .venv/bin/activate`.

## Uruchomienie

Aplikację uruchamiamy z folderu projektu, bo tam powstaje folder `wyniki/`:

```
python -m streamlit run app.py
```

Aplikacja otworzy się w przeglądarce pod adresem http://localhost:8501.
Dane nie są nigdzie wysyłane, wszystko liczy się na tym komputerze.

Na początek można użyć pliku `data/przyklad.csv` z danymi 2000 wymyślonych osób.
Aplikacja zaproponuje w nim do usunięcia kolumny `imie` i `pesel`.

## Docker

Trzeba mieć zainstalowany Docker Desktop.

```
docker build -t synth-anon .
docker run --rm -p 8501:8501 -v "${PWD}/wyniki:/app/wyniki" synth-anon
```

Aplikacja działa wtedy pod adresem http://localhost:8501, a wyniki trafiają do
folderu `wyniki/` na dysku. Polecenia są dla PowerShella. W zwykłym wierszu
poleceń Windows zamiast `${PWD}` wpisujemy `%cd%`. Na Linuksie najpierw tworzymy
folder poleceniem `mkdir -p wyniki`, inaczej aplikacja nie będzie mogła do niego
zapisywać.

## Testy

```
python -m pytest
```

Testów jest 40. Sprawdzają wczytywanie i czyszczenie danych, trzy algorytmy,
miary podobieństwa i prywatności, zapis wyników oraz interfejs. Nie potrzebują
internetu ani prawdziwych danych.

## Wyniki

Każde generowanie tworzy folder `wyniki/<data_godzina>_<nazwa_pliku>/`.
W środku są:

- `syntetyczne_<algorytm>.csv` – dane syntetyczne,
- `testy_<algorytm>.csv` – wynik testu dla każdej kolumny,
- `tabela_porownawcza.csv` – porównanie algorytmów,
- `metryki.json` – te same miary w formacie JSON,
- `ustawienia.json` – plik, algorytmy, parametry, ziarno, wersje bibliotek i sprzęt.

Pliki CSV są zapisane w UTF-8 z BOM, więc Excel poprawnie pokazuje polskie znaki.
Separatorem jest przecinek, dlatego w polskim Excelu plik najlepiej otworzyć przez
Dane → Z pliku tekstowego/CSV.

## Odtwarzalność

To samo ziarno i te same ustawienia w tym samym środowisku dają za każdym razem
identyczne wyniki. Gaussian Copula daje identyczne wyniki także na innych
komputerach. Wyniki CTGAN i TVAE mogą się między środowiskami (np. Windows
i Docker) nieznacznie różnić, bo sieci neuronowe korzystają z bibliotek
obliczeniowych zależnych od systemu. Wnioski z porównania algorytmów pozostają
te same.

## Pliki projektu

```
app.py                  interfejs (Streamlit)
synthanon/data.py       wczytywanie, identyfikatory, czyszczenie, podział
synthanon/generators.py Gaussian Copula, CTGAN, TVAE
synthanon/similarity.py testy KS i chi-kwadrat, różnica korelacji
synthanon/privacy.py    DCR, kopie, atak MIA
synthanon/experiment.py cały przebieg i zapis wyników
tests/                  testy (pytest)
data/przyklad.csv       plik przykładowy z wymyślonymi danymi
requirements.txt        biblioteki potrzebne do działania
requirements-dev.txt    dodatkowo biblioteki do testów
Dockerfile              obraz Dockera
```
