"""Interfejs aplikacji Synth-anon. Uruchomienie: python -m streamlit run app.py"""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from synthanon.data import NUMERICAL, detect_column_types, detect_identifiers, load_csv
from synthanon.experiment import comparison_table, evaluate_algorithm, prepare, save_results
from synthanon.generators import ALGORITHMS, DEFAULT_PARAMS

st.set_page_config(page_title="Synth-anon", layout="wide")
st.title("Synth-anon")
st.caption("Anonimizacja danych tabelarycznych za pomocą danych syntetycznych")

state = st.session_state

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
"""

with st.sidebar:
    page = st.radio("Krok", ["1. Dane", "2. Generowanie", "3. Wyniki"])

# ---------- 1. Dane ----------
if page == "1. Dane":
    file = st.file_uploader("Plik CSV", type="csv")
    if file is not None:
        df = load_csv(file)
        st.write(f"Wierszy: {len(df)}, kolumn: {df.shape[1]}")
        st.dataframe(df.head(10))

        types = detect_column_types(df)
        st.dataframe(pd.DataFrame({"kolumna": list(types), "typ": list(types.values())}),
                     hide_index=True)

        suggested = detect_identifiers(df)
        if suggested:
            st.write("Proponowane do usunięcia:")
            for col, reason in suggested.items():
                st.write(f"- {col} ({reason})")
        drop = st.multiselect("Kolumny do usunięcia", list(df.columns),
                              default=list(suggested))
        train_pct = st.slider("Zbiór uczący [%]", 50, 90, 70, step=5)
        st.caption(f"Pozostałe {100 - train_pct}% to zbiór kontrolny do oceny prywatności.")
        c1, c2 = st.columns(2)
        seed = c1.number_input("Ziarno", value=42, step=1)
        max_rows = c2.number_input("Maks. liczba wierszy", 1000, 1_000_000, 50_000, step=1000)

        if st.button("Przygotuj dane", type="primary"):
            try:
                state.prepared = prepare(df, drop, seed=int(seed), max_rows=int(max_rows),
                                         train_size=train_pct / 100)
                state.seed = int(seed)
                state.name = file.name.rsplit(".", 1)[0]
                state.pop("results", None)
            except ValueError as error:
                st.error(str(error))
        if "prepared" in state:
            p = state.prepared
            st.success(f"Gotowe. Zbiór uczący: {len(p['train'])}, "
                       f"kontrolny: {len(p['holdout'])}.")
            st.json(p["raport"])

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

        if st.button("Generuj", type="primary", disabled=not chosen):
            results = {}
            progress = st.progress(0.0)
            for i, name in enumerate(chosen):
                progress.progress(i / len(chosen), f"{name} ({i + 1}/{len(chosen)})")
                results[name] = evaluate_algorithm(name, state.prepared,
                                                   params.get(name, {}), state.seed)
            progress.progress(1.0, "Gotowe")
            state.results = results
            state.table = comparison_table(results)
            settings = {"plik": state.name, "algorytmy": chosen, "parametry": params,
                        "ziarno": state.seed, "przygotowanie": state.prepared["raport"]}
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
        st.dataframe(state.table.style.format("{:.3f}"))
        st.download_button("Pobierz tabelę", state.table.to_csv().encode("utf-8"),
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
        else:
            counts = pd.DataFrame({
                "rzeczywiste": train[column].astype(str).value_counts(normalize=True),
                "syntetyczne": r["dane"][column].astype(str).value_counts(normalize=True),
            }).fillna(0)
            counts.plot.bar(ax=ax)
        ax.legend()
        st.pyplot(fig)

        st.subheader("Prywatność")
        priv = r["prywatnosc"]
        c1, c2, c3 = st.columns(3)
        c1.metric("DCR syntetyczne / kontrolne",
                  f"{priv['DCR_syntetyczne']:.3f} / {priv['DCR_kontrolne']:.3f}")
        c2.metric("Kopie", f"{priv['kopie_proc']:.1f}%")
        c3.metric("AUC ataku MIA", f"{priv['MIA_AUC']:.3f}")

        st.download_button("Pobierz dane syntetyczne",
                           r["dane"].to_csv(index=False).encode("utf-8"),
                           f"syntetyczne_{name.replace(' ', '_')}.csv")