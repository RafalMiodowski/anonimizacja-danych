"""Interfejs aplikacji Synth-anon. Uruchomienie: python -m streamlit run app.py"""

import io

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from synthanon.data import NUMERICAL, detect_column_types, detect_identifiers, load_csv
from synthanon.experiment import comparison_table, evaluate_algorithm, prepare, save_results
from synthanon.generators import ALGORITHMS, DEFAULT_PARAMS
from synthanon.privacy import MIN_ATTACK_RECORDS

MAX_SEED = 2**32 - 1  # największe ziarno, które przyjmują numpy i scikit-learn
CTGAN_PAC = 10  # CTGAN wymaga rozmiaru batcha podzielnego przez tę liczbę
MAX_BARS = 20  # na wykresie kategorii pokazujemy tyle najczęstszych

st.set_page_config(page_title="Synth-anon", layout="wide")

state = st.session_state

HELP = """
**Do czego służy aplikacja**

Aplikacja tworzy sztuczne dane na wzór prawdziwych. Mają one podobne cechy,
ale nie opisują żadnej prawdziwej osoby. Takie dane łatwiej bezpiecznie
przekazać dalej, np. do testów albo analiz.

**Krok 1. Dane**

Wgraj plik CSV. Aplikacja pokaże jego początek i rozpozna typy kolumn.
Zaznaczy też kolumny, po których można rozpoznać osobę, np. imię, PESEL
albo numer klienta. Zaznaczone kolumny zostaną usunięte. Listę możesz zmienić.

Dane są dzielone na dwie części. Na pierwszej uczą się algorytmy.
Druga służy tylko do sprawdzenia prywatności.

**Krok 2. Generowanie**

Wybierz algorytmy. Każdy uczy się na danych i tworzy tyle samo nowych rekordów.
Gaussian Copula liczy szybko. CTGAN i TVAE to sieci neuronowe, więc mogą liczyć
nawet kilkadziesiąt minut. W tym czasie nie zmieniaj kroku.
Wyniki zapisują się same w folderze „wyniki”.

**Krok 3. Wyniki**

Podobieństwo pokazuje, czy sztuczne dane mają podobne wartości i proporcje
jak prawdziwe. Wykres pokazuje obie wersje obok siebie.

Prywatność pokazuje, czy sztuczne rekordy nie są kopiami prawdziwych
i czy da się odgadnąć, kto był w danych. Wynik ataku blisko 0,5 oznacza,
że atakujący tylko zgaduje. To dobry wynik.

Tabelę i sztuczne dane możesz pobrać jako pliki CSV.

**Warto wiedzieć**

Dane nie są nigdzie wysyłane. Aplikacja działa na tym komputerze.
To samo ziarno i te same ustawienia pozwalają powtórzyć eksperyment.
"""


@st.dialog("Jak działa aplikacja", width="large")
def show_help():
    """Okno z opisem aplikacji dla osoby bez wiedzy technicznej."""
    st.markdown(HELP)


title_col, help_col = st.columns([20, 1], vertical_alignment="center")
title_col.title("Synth-anon")
if help_col.button("", icon=":material/info:", key="pomoc", help="Jak działa aplikacja"):
    show_help()
st.caption("Anonimizacja danych tabelarycznych za pomocą danych syntetycznych")

EXPLANATION = """
**Algorytmy**
- Gaussian Copula – model statystyczny, osobno modeluje rozkład każdej kolumny,
  a zależności między kolumnami opisuje kopułą Gaussa.
- CTGAN – sieć GAN. Generator tworzy rekordy, a dyskryminator próbuje odróżnić je od prawdziwych.
- TVAE – autoenkoder wariacyjny. Uczy się kompresować i odtwarzać rekordy,
  nowe rekordy powstają z losowych wektorów.

**Podobieństwo**
- KS – różnica rozkładów kolumny liczbowej (0 = takie same).
- Chi-kwadrat – porównanie proporcji kategorii. Kolumna jest zgodna, gdy p > 0,05.
- Różnica korelacji – średnia różnica korelacji Pearsona między kolumnami liczbowymi.

**Prywatność**
- DCR – odległość rekordu syntetycznego od najbliższego rekordu uczącego.
  Porównujemy ją z tą samą odległością dla zbioru kontrolnego. Jeśli syntetyczne
  są dużo bliżej, model kopiuje dane.
- Kopie – ile rekordów syntetycznych jest identycznych z uczącymi.
- AUC ataku MIA – jak dobrze atakujący odgaduje, czy osoba była w danych uczących.
  0,5 to zgadywanie (dobrze), 1 to pełny sukces ataku (źle).
- Dokładność ataku MIA – odsetek trafnych odpowiedzi atakującego.
  0,5 to zgadywanie (dobrze), 1 to same trafienia (źle).
"""


@st.cache_data(show_spinner="Wczytywanie pliku...")
def read_file(data: bytes) -> tuple:
    """Wczytuje plik i rozpoznaje kolumny raz. Kolejne kliknięcia korzystają z wyniku."""
    df = load_csv(io.BytesIO(data))
    return df, detect_column_types(df), detect_identifiers(df)


with st.sidebar:
    page = st.radio("Krok", ["1. Dane", "2. Generowanie", "3. Wyniki"])

# ---------- 1. Dane ----------
if page == "1. Dane":
    file = st.file_uploader("Plik CSV", type="csv")
    if file is None and "prepared" in state:
        st.info(f"Przygotowane dane: {state.name}. Aby je zmienić, wgraj nowy plik.")
    if file is not None:
        try:
            df, types, suggested = read_file(file.getvalue())
        except ValueError as error:
            st.error(f"Nie udało się wczytać pliku: {error}")
            st.stop()

        # Inny plik niż przygotowany: wcześniejsze dane i wyniki są nieaktualne.
        if state.get("file_key") != (file.name, file.size):
            for key in ("prepared", "results", "table", "folder"):
                state.pop(key, None)

        st.write(f"Wierszy: {len(df)}, kolumn: {df.shape[1]}")
        st.dataframe(df.head(10))
        st.dataframe(pd.DataFrame({"kolumna": list(types), "typ": list(types.values())}),
                     hide_index=True)

        if suggested:
            st.write("Proponowane do usunięcia:")
            for col, reason in suggested.items():
                st.write(f"- {col} ({reason})")
        drop = st.multiselect("Kolumny do usunięcia", list(df.columns),
                              default=list(suggested))
        train_pct = st.slider("Zbiór uczący [%]", 50, 90, 70, step=5)
        st.caption(f"Pozostałe {100 - train_pct}% to zbiór kontrolny do oceny prywatności.")
        c1, c2 = st.columns(2)
        seed = c1.number_input("Ziarno", min_value=0, max_value=MAX_SEED, value=42, step=1)
        max_rows = c2.number_input("Maks. liczba wierszy", 1000, 1_000_000, 50_000, step=1000)

        if st.button("Przygotuj dane", type="primary"):
            try:
                state.prepared = prepare(df, drop, seed=int(seed), max_rows=int(max_rows),
                                         train_size=train_pct / 100)
                state.seed = int(seed)
                state.name = file.name.rsplit(".", 1)[0]
                state.file_key = (file.name, file.size)
                for key in ("results", "table", "folder"):
                    state.pop(key, None)
            except ValueError as error:
                st.error(str(error))
        if "prepared" in state:
            p = state.prepared
            st.success(f"Gotowe. Zbiór uczący: {len(p['train'])}, "
                       f"kontrolny: {len(p['holdout'])}.")
            st.json(p["raport"])
        if len(p["holdout"]) < MIN_ATTACK_RECORDS:
            st.warning(f"Zbiór kontrolny ma mniej niż {MIN_ATTACK_RECORDS} rekordów. "
                        "Atak MIA nie zostanie policzony, a DCR kontrolne będzie mało "
                        "dokładne. Zmniejsz udział zbioru uczącego albo użyj większego pliku.")

# ---------- 2. Generowanie ----------
elif page == "2. Generowanie":
    if "prepared" not in state:
        st.info("Najpierw przygotuj dane.")
    else:
        chosen = st.multiselect("Algorytmy", list(ALGORITHMS), default=list(ALGORITHMS))
        params = {}
        with st.expander("Parametry"):
            distribution = st.selectbox("Gaussian Copula – rozkład",
                                        ["beta", "norm", "uniform", "truncnorm"])
            params["Gaussian Copula"] = {"default_distribution": distribution}
            for name in ["CTGAN", "TVAE"]:
                c1, c2 = st.columns(2)
                epochs = c1.number_input(f"{name} – epoki", 1, 2000,
                                         DEFAULT_PARAMS[name]["epochs"])
                batch = c2.number_input(f"{name} – batch", 10, 5000,
                                        DEFAULT_PARAMS[name]["batch_size"], step=10)
                params[name] = {"epochs": int(epochs), "batch_size": int(batch)}

        batch_ok = "CTGAN" not in chosen or params["CTGAN"]["batch_size"] % CTGAN_PAC == 0
        if not batch_ok:
            st.error(f"CTGAN – batch musi być wielokrotnością {CTGAN_PAC}.")

        if st.button("Generuj", type="primary", key="generuj", disabled=not chosen or not batch_ok):
            results, failed = {}, {}
            progress = st.progress(0.0)
            for i, name in enumerate(chosen):
                progress.progress(i / len(chosen), f"{name} ({i + 1}/{len(chosen)})")
                try:
                    results[name] = evaluate_algorithm(name, state.prepared,
                                                       params.get(name, {}), state.seed)
                except Exception as error:  # błąd jednego algorytmu nie przerywa pozostałych
                    failed[name] = str(error)
            progress.progress(1.0, "Gotowe")
            for name, error in failed.items():
                st.error(f"{name}: nie udało się wygenerować danych ({error})")

            for key in ("results", "table", "folder"):
                state.pop(key, None)
            if results:
                state.results = results
                state.table = comparison_table(results)
                settings = {"plik": state.name, "algorytmy": list(results),
                            "parametry": params, "ziarno": state.seed,
                            "przygotowanie": state.prepared["raport"], "bledy": failed}
                state.folder = save_results(results, state.table, settings, state.name)

        if "results" in state:
            st.success(f"Zapisano w: {state.folder}")
            for name, r in state.results.items():
                st.write(f"**{name}**")
                st.dataframe(r["dane"].head(5))

# ---------- 3. Wyniki ----------
else:
    if "results" not in state:
        st.info("Najpierw wygeneruj dane.")
    else:
        st.subheader("Porównanie algorytmów")
        st.dataframe(state.table.style.format("{:.3f}", na_rep="–"))
        st.download_button("Pobierz tabelę", state.table.to_csv().encode("utf-8-sig"),
                           "tabela_porownawcza.csv")
        with st.expander("Opis algorytmów i miar"):
            st.markdown(EXPLANATION)

        name = st.selectbox("Algorytm", list(state.results))
        r = state.results[name]
        train = state.prepared["train"]
        types = state.prepared["types"]

        st.subheader("Podobieństwo")
        st.dataframe(r["podobienstwo"]["testy"], hide_index=True)
        column = st.selectbox("Kolumna", list(types))
        fig, ax = plt.subplots(figsize=(6, 3))
        if types[column] == NUMERICAL:
            ax.hist([train[column].dropna(), r["dane"][column].dropna()], bins=30,
                    label=["rzeczywiste", "syntetyczne"])
            ax.set_ylabel("liczba rekordów")
        else:
            counts = pd.DataFrame({
                "rzeczywiste": train[column].astype(str).value_counts(normalize=True),
                "syntetyczne": r["dane"][column].astype(str).value_counts(normalize=True),
            }).fillna(0).sort_values("rzeczywiste", ascending=False)
            if len(counts) > MAX_BARS:
                st.caption(f"Pokazano {MAX_BARS} najczęstszych z {len(counts)} kategorii.")
                counts = counts.head(MAX_BARS)
            counts.plot.bar(ax=ax)
            ax.set_ylabel("udział")
        ax.set_xlabel(column)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)  # bez tego każdy wykres zostaje w pamięci

        st.subheader("Prywatność")
        priv = r["prywatnosc"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("DCR syntetyczne / kontrolne",
                  f"{priv['DCR_syntetyczne']:.3f} / {priv['DCR_kontrolne']:.3f}")
        c2.metric("Kopie", f"{priv['kopie_proc']:.1f}%")
        c3.metric("AUC ataku MIA", f"{priv['MIA_AUC']:.3f}".replace("nan", "–"))
        c4.metric("Dokładność ataku MIA", f"{priv['MIA_dokladnosc']:.3f}".replace("nan", "–"))

        st.download_button("Pobierz dane syntetyczne",
                           r["dane"].to_csv(index=False).encode("utf-8-sig"),
                           f"syntetyczne_{name.replace(' ', '_')}.csv")