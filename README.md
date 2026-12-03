# Anonimizacja danych przez generowanie danych syntetycznych Synth-anon

Aplikacja do anonimizacji danych tabelarycznych. Na podstawie prawdziwych danych
tworzy dane syntetyczne trzema algorytmami: Gaussian Copula, CTGAN i TVAE
(biblioteka SDV). Potem sprawdza, jak bardzo dane syntetyczne są podobne do
prawdziwych i czy chronią prywatność.

Projekt powstał w ramach pracy inżynierskiej „Implementacja systemu do
anonimizacji danych przy użyciu algorytmów generowania danych syntetycznych”.

## Jak działa

Aplikacja ma trzy kroki.

1. Dane. Wczytujemy plik CSV. Aplikacja rozpoznaje typy kolumn i zaznacza
   kolumny, po których można rozpoznać osobę (np. imię, PESEL, numer klienta).
   Usuwa puste kolumny, puste wiersze i duplikaty. Dzieli dane na zbiór uczący
   i kontrolny.
2. Generowanie. Wybrane algorytmy uczą się na zbiorze uczącym i tworzą tyle samo
   nowych rekordów. Parametry można zmienić.
3. Wyniki. Tabela porównuje algorytmy.
   Podobieństwo mierzą test Kołmogorowa-Smirnowa, test chi-kwadrat i różnica
   korelacji. Prywatność mierzą odległość do najbliższego rekordu (DCR),
   odsetek kopii i symulowany atak wnioskowania o przynależności (MIA).

Wyniki zapisują się same w folderze `wyniki/`.

## Wymagania

Potrzebny jest Python 3.13. Karta graficzna NVIDIA nie jest wymagana,
ale przyspiesza CTGAN i TVAE. Można też użyć Dockera (opis niżej).

## Instalacja

W folderze projektu:

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-dev.txt
```

Na Linuksie środowisko aktywujemy poleceniem `source .venv/bin/activate`.

### Karta graficzna

Zwykła instalacja liczy na procesorze. Żeby liczyć na karcie NVIDIA,
najpierw instalujemy PyTorch z obsługą CUDA, a dopiero potem resztę:

```
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-dev.txt
```

Sprawdzenie:

```
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Jeśli wyjdzie `2.11.0+cu128 True`, karta działa.

## Uruchomienie

Aplikację uruchamiamy z folderu projektu, bo tam tworzy się folder `wyniki/`:

```
python -m streamlit run app.py
```

Aplikacja otworzy się w przeglądarce pod adresem http://localhost:8501.
Dane nie są nigdzie wysyłane, wszystko liczy się na tym komputerze.

Na początek można użyć pliku `data/przyklad.csv`. Jest w nim 2000 wymyślonych
osób. Kolumny `imie` i `pesel` aplikacja zaproponuje do usunięcia.

## Docker

Trzeba mieć zainstalowany Docker Desktop. Obraz liczy na procesorze.

```
docker build -t synth-anon .
docker run --rm -p 8501:8501 -v "${PWD}/wyniki:/app/wyniki" synth-anon
```

Aplikacja działa pod adresem http://localhost:8501, a wyniki trafiają do folderu
`wyniki/` na dysku. Polecenia są dla PowerShella. W zwykłym wierszu poleceń
Windows zamiast `${PWD}` wpisujemy `%cd%`. Na Linuksie trzeba najpierw utworzyć
folder poleceniem `mkdir -p wyniki`, inaczej aplikacja nie będzie mogła do niego
zapisywać.

## Testy

```
python -m pytest
```

Jest 40 testów. Sprawdzają wczytywanie i czyszczenie danych, trzy algorytmy,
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

Pliki CSV są w UTF-8 z BOM, więc Excel pokazuje polskie znaki. Separatorem jest
przecinek, dlatego w polskim Excelu plik otwieramy przez Dane → Z pliku
tekstowego/CSV.

## Odtwarzalność

To samo ziarno i te same ustawienia w tym samym środowisku (np. w obrazie Dockera)
dają za każdym razem identyczne wyniki. Gaussian Copula daje identyczne wyniki także
na innych komputerach. Wyniki CTGAN i TVAE mogą się nieznacznie różnić między
środowiskami (np. Windows i Docker), bo korzystają z różnych bibliotek obliczeniowych,
ale wnioski z porównania pozostają te same. Na karcie graficznej (GPU) CTGAN i TVAE
mogą się różnić także między kolejnymi uruchomieniami.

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
