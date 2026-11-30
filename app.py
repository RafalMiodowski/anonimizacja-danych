"""Interfejs aplikacji Synth-anon. Uruchomienie: python -m streamlit run app.py"""

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from synthanon.data import NUMERICAL, detect_column_types, detect_identifiers, load_csv
from synthanon.experiment import comparison_table, evaluate_algorithm, prepare, save_results
from synthanon.generators import ALGORITHMS, DEFAULT_PARAMS
from synthanon.privacy import MIN_ATTACK_RECORDS

MAX_SEED = 2**32 - 1  # największe ziarno, które przyjmują numpy i scikit-learn
CTGAN_PAC = 10  # CTGAN wymaga rozmiaru batcha podzielnego przez tę liczbę
MAX_BARS = 20  # na wykresie kategorii pokazujemy tyle najczęstszych
REAL_COLOR, SYNTH_COLOR = "#2e7d6b", "#e8964a"  # kolory danych na wykresach
GC_DISTRIBUTIONS = ["beta", "norm", "truncnorm", "uniform", "gamma", "gaussian_kde"]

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

st.set_page_config(page_title="Synth-anon", page_icon=":material/shield_person:",
                   layout="wide")

state = st.session_state


@st.cache_data(show_spinner="Wczytywanie pliku...")
def read_file(data: bytes) -> tuple:
    """Wczytuje plik i rozpoznaje kolumny raz. Kolejne kliknięcia korzystają z wyniku."""
    df = load_csv(io.BytesIO(data))
    return df, detect_column_types(df), detect_identifiers(df)


def store_file(key: str):
    """Po zmianie pliku zapamiętuje nowy plik i usuwa dane oraz wyniki poprzedniego."""
    for old in ("upload", "prepared", "results", "table", "folder", "failed"):
        state.pop(old, None)
    if state[key] is not None:
        state.upload = {"name": state[key].name, "data": state[key].getvalue()}


def request_reset():
    """Zaznacza prośbę o wyczyszczenie aplikacji (wykonaną na początku kolejnego przebiegu)."""
    state.reset_requested = True


def reset_app():
    """Czyści cały stan aplikacji: plik, ustawienia i wyniki."""
    resets = state.get("resets", 0) + 1
    state.clear()
    state.resets = resets  # nowy klucz czyści też pole wyboru pliku


def comparison_chart(real: pd.Series, synth: pd.Series, numeric: bool):
    """Wykres rozkładu kolumny w danych rzeczywistych i syntetycznych."""
    fig, ax = plt.subplots(figsize=(7, 3))
    if numeric:
        real, synth = real.dropna(), synth.dropna()
        both = pd.concat([real, synth])
        bins = 30
        if len(both) and (both % 1 == 0).all():
            # Liczby całkowite: każdy słupek obejmuje tyle samo wartości,
            # inaczej niektóre słupki byłyby sztucznie wyższe.
            width = max(1, int(np.ceil((both.max() - both.min() + 1) / 30)))
            bins = np.arange(both.min(), both.max() + width + 1, width) - 0.5
        ax.hist([real, synth], bins=bins, color=[REAL_COLOR, SYNTH_COLOR],
                label=["rzeczywiste", "syntetyczne"])
        ax.set_ylabel("liczba rekordów")
    else:
        counts = pd.DataFrame({
            "rzeczywiste": real.astype(str).value_counts(normalize=True),
            "syntetyczne": synth.astype(str).value_counts(normalize=True),
        }).fillna(0).sort_values("rzeczywiste", ascending=False)
        if len(counts) > MAX_BARS:
            st.caption(f"Pokazano {MAX_BARS} najczęstszych z {len(counts)} kategorii.")
            counts = counts.head(MAX_BARS)
        counts.plot.bar(ax=ax, color=[REAL_COLOR, SYNTH_COLOR],
                        rot=0 if len(counts) <= 5 else 45)
        ax.set_ylabel("udział")
    ax.set_xlabel(real.name)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    st.pyplot(fig, width="content")
    plt.close(fig)  # bez tego każdy wykres zostaje w pamięci


if state.get("reset_requested"):
    reset_app()

# ---------- nagłówek ----------
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("Synth-anon", icon=":material/shield_person:", anchor=False)
    st.button("Zacznij od nowa", icon=":material/restart_alt:", key="reset",
              on_click=request_reset)
st.caption("Anonimizacja danych tabelarycznych za pomocą danych syntetycznych. "
           "Dane nie opuszczają tego komputera.")

# ---------- 1. Dane ----------
with st.container(border=True):
    st.subheader(":material/upload_file: 1. Dane", anchor=False)
    st.caption("Wczytaj plik CSV, usuń kolumny identyfikujące i podziel dane.")
    file_key = f"plik_{state.get('resets', 0)}"
    st.file_uploader("Plik CSV", type="csv", key=file_key, on_change=store_file,
                     args=(file_key,))
    upload = state.get("upload")
    if upload is None:
        st.stop()  # kolejne sekcje pojawią się po wczytaniu pliku
    try:
        df, types, suggested = read_file(upload["data"])
    except ValueError as error:
        st.error(f"Nie udało się wczytać pliku: {error}")
        st.stop()

    preview_tab, types_tab = st.tabs([f"Podgląd ({len(df)} wierszy, {df.shape[1]} kolumn)",
                                      "Typy kolumn"])
    preview_tab.dataframe(df.head(10))
    types_tab.dataframe(pd.DataFrame({"kolumna": list(types), "typ": list(types.values())}),
                        hide_index=True)

    if suggested:
        st.markdown("Proponowane do usunięcia: " + ", ".join(
            f"`{col}` ({reason})" for col, reason in suggested.items()))
    else:
        st.caption("Nie znaleziono kolumn z identyfikatorami.")
    drop = st.multiselect("Kolumny do usunięcia", list(df.columns), default=list(suggested))
    c1, c2, c3 = st.columns(3)
    train_pct = c1.slider("Zbiór uczący [%]", 50, 90, 70, step=5, key="train_pct",
                          help="Pozostała część to zbiór kontrolny do oceny prywatności.")
    seed = c2.number_input("Ziarno", 0, MAX_SEED, 42, step=1, key="seed")
    max_rows = c3.number_input("Maks. liczba wierszy", 1000, 1_000_000, 50_000, step=1000,
                               key="max_rows")
    if st.button("Przygotuj dane", type="primary", key="przygotuj",
                 icon=":material/cleaning_services:"):
        try:
            state.prepared = prepare(df, drop, seed=int(seed), max_rows=int(max_rows),
                                     train_size=train_pct / 100)
            state.prepared_seed = int(seed)
            state.name = upload["name"].rsplit(".", 1)[0]
            for key in ("results", "table", "folder", "failed"):
                state.pop(key, None)
            st.toast("Dane przygotowane", icon=":material/check:")
        except ValueError as error:
            st.error(str(error))

    if "prepared" not in state:
        st.stop()
    p = state.prepared
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Zbiór uczący", len(p["train"]), border=True)
    m2.metric("Zbiór kontrolny", len(p["holdout"]), border=True)
    m3.metric("Usunięte duplikaty", p["raport"]["duplikaty"], border=True)
    m4.metric("Usunięte puste wiersze", p["raport"]["puste_wiersze"], border=True)
    if len(p["holdout"]) < MIN_ATTACK_RECORDS:
        st.warning(f"Zbiór kontrolny ma mniej niż {MIN_ATTACK_RECORDS} rekordów. "
                   "Atak MIA nie zostanie policzony. Zmniejsz udział zbioru uczącego "
                   "albo użyj większego pliku.")

# ---------- 2. Generowanie ----------
with st.container(border=True):
    st.subheader(":material/model_training: 2. Generowanie", anchor=False)
    st.caption("Wybierz algorytmy. CTGAN i TVAE uczą się dłużej niż Gaussian Copula.")
    chosen = st.multiselect("Algorytmy", list(ALGORITHMS), default=list(ALGORITHMS),
                            key="algorithms")
    params = {}
    with st.expander("Parametry (domyślnie wartości biblioteki SDV)"):
        distribution = st.selectbox("Gaussian Copula – rozkład", GC_DISTRIBUTIONS,
                                    key="gc_distribution")
        params["Gaussian Copula"] = {"default_distribution": distribution}
        for name in ["CTGAN", "TVAE"]:
            c1, c2 = st.columns(2)
            epochs = c1.number_input(f"{name} – epoki", 1, 2000,
                                     DEFAULT_PARAMS[name]["epochs"], key=f"{name}_epochs")
            batch = c2.number_input(f"{name} – batch", 10, 5000,
                                    DEFAULT_PARAMS[name]["batch_size"], step=10,
                                    key=f"{name}_batch")
            params[name] = {**DEFAULT_PARAMS[name], "epochs": int(epochs),
                            "batch_size": int(batch)}

    batch_ok = "CTGAN" not in chosen or params["CTGAN"]["batch_size"] % CTGAN_PAC == 0
    if not batch_ok:
        st.error(f"CTGAN – batch musi być wielokrotnością {CTGAN_PAC}.")

    if st.button("Generuj", type="primary", key="generuj", icon=":material/play_arrow:",
                 disabled=not chosen or not batch_ok):
        results, failed = {}, {}
        progress = st.progress(0.0)
        for i, name in enumerate(chosen):
            progress.progress(i / len(chosen), f"{name} ({i + 1}/{len(chosen)})")
            try:
                results[name] = evaluate_algorithm(name, p, params[name], state.prepared_seed)
            except Exception as error:  # błąd jednego algorytmu nie przerywa pozostałych
                failed[name] = str(error)
        progress.empty()
        state.failed = failed
        for key in ("results", "table", "folder"):
            state.pop(key, None)
        if results:
            state.results = results
            state.table = comparison_table(results)
            settings = {"plik": state.name, "algorytmy": list(results), "parametry": params,
                        "ziarno": state.prepared_seed, "przygotowanie": p["raport"],
                        "bledy": failed}
            state.folder = save_results(results, state.table, settings, state.name)
            st.toast("Wyniki zapisane", icon=":material/check:")

    for name, error in state.get("failed", {}).items():
        st.error(f"{name}: nie udało się wygenerować danych ({error})")
    if "results" not in state:
        st.stop()
    st.caption(f":material/folder: Wyniki zapisano w folderze: `{state.folder}`")

# ---------- 3. Wyniki ----------
with st.container(border=True):
    st.subheader(":material/monitoring: 3. Wyniki", anchor=False)
    st.caption("Porównanie algorytmów pod względem podobieństwa i prywatności.")
    st.dataframe(state.table.style.format("{:.3f}", na_rep="–"))

    c1, c2 = st.columns(2)
    name = c1.selectbox("Algorytm", list(state.results), key="wynik_algorytm")
    column = c2.selectbox("Kolumna", list(p["types"]), key="wynik_kolumna")
    r = state.results[name]

    similarity_tab, privacy_tab, help_tab = st.tabs(["Podobieństwo", "Prywatność",
                                                     "Opis miar"])
    with similarity_tab:
        chart_col, tests_col = st.columns([3, 2])
        with chart_col:
            comparison_chart(p["train"][column], r["dane"][column],
                             p["types"][column] == NUMERICAL)
        with tests_col:
            tests = r["podobienstwo"]["testy"].style.format(
                {"statystyka": "{:.4f}", "p": lambda v: "<0.0001" if v < 0.0001 else f"{v:.4f}"},
                na_rep="–")
            st.dataframe(tests, hide_index=True)
    with privacy_tab:
        priv = r["prywatnosc"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("DCR syntetyczne / kontrolne",
                  f"{priv['DCR_syntetyczne']:.3f} / {priv['DCR_kontrolne']:.3f}", border=True)
        c2.metric("Kopie", f"{priv['kopie_proc']:.1f}%", border=True)
        c3.metric("AUC ataku MIA", f"{priv['MIA_AUC']:.3f}".replace("nan", "–"), border=True)
        c4.metric("Dokładność ataku MIA",
                  f"{priv['MIA_dokladnosc']:.3f}".replace("nan", "–"), border=True)
    with help_tab:
        st.markdown(EXPLANATION)