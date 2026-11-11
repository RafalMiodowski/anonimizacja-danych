"""Interfejs graficzny systemu (etap 5). Uruchomienie: python -m streamlit run app.py"""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from synthanon.data import NUMERICAL, detect_column_types, detect_identifiers, load_csv
from synthanon.experiment import comparison_table, evaluate_algorithm, prepare, save_results
from synthanon.generators import ALGORITHMS, DEFAULT_PARAMS

st.set_page_config(page_title="Anonimizacja danych", layout="wide")
st.title("Anonimizacja danych przez generowanie danych syntetycznych")

state = st.session_state
tab_data, tab_generate, tab_results = st.tabs(["1. Dane", "2. Generowanie", "3. Wyniki"])

# ---------- 1. Dane ----------
with tab_data:
    file = st.file_uploader("Wczytaj plik CSV", type="csv")
    if file is not None:
        df = load_csv(file)
        st.write(f"Liczba rekordów: {len(df)}, liczba kolumn: {df.shape[1]}")
        st.dataframe(df.head(10))

        types = detect_column_types(df)
        st.dataframe(pd.DataFrame({"kolumna": list(types), "typ": list(types.values())}),
                     hide_index=True)

        suggested = detect_identifiers(df)
        drop = st.multiselect("Kolumny do usunięcia (identyfikatory bezpośrednie)",
                              list(df.columns), default=suggested)
        seed = st.number_input("Ziarno losowości", value=42, step=1)

        if st.button("Przygotuj dane"):
            state.prepared = prepare(df, drop, seed=int(seed))
            state.seed = int(seed)
            state.name = file.name.rsplit(".", 1)[0]
            state.pop("results", None)
        if "prepared" in state:
            p = state.prepared
            st.success(f"Dane przygotowane: zbiór uczący {len(p['train'])} rekordów, "
                       f"zbiór kontrolny {len(p['holdout'])} rekordów.")
            st.json(p["raport"])

# ---------- 2. Generowanie ----------
with tab_generate:
    if "prepared" not in state:
        st.info("Najpierw wczytaj i przygotuj dane w zakładce 1.")
    else:
        chosen = st.multiselect("Algorytmy", list(ALGORITHMS), default=list(ALGORITHMS))
        params = {}
        with st.expander("Parametry algorytmów"):
            distribution = st.selectbox("Gaussian Copula: rozkład cech liczbowych",
                                        ["beta", "norm", "uniform", "truncnorm"])
            params["Gaussian Copula"] = {"default_distribution": distribution}
            for name in ["CTGAN", "TVAE"]:
                c1, c2 = st.columns(2)
                epochs = c1.number_input(f"{name}: liczba epok", 1, 2000,
                                         DEFAULT_PARAMS[name]["epochs"])
                batch = c2.number_input(f"{name}: rozmiar paczki", 10, 5000,
                                        DEFAULT_PARAMS[name]["batch_size"], step=10)
                params[name] = {"epochs": int(epochs), "batch_size": int(batch)}

        if st.button("Generuj i oceń", disabled=not chosen):
            results = {}
            progress = st.progress(0.0)
            for i, name in enumerate(chosen):
                progress.progress(i / len(chosen), f"Algorytm {i + 1} z {len(chosen)}: {name}")
                results[name] = evaluate_algorithm(name, state.prepared,
                                                   params.get(name, {}), state.seed)
            progress.progress(1.0, "Gotowe")
            state.results = results
            state.table = comparison_table(results)
            settings = {"plik": state.name, "algorytmy": chosen, "parametry": params,
                        "ziarno": state.seed, "przygotowanie": state.prepared["raport"]}
            state.folder = save_results(results, state.table, settings, state.name)

        if "results" in state:
            st.success(f"Wyniki zapisano w folderze: {state.folder}")
            for name, r in state.results.items():
                st.write(f"**{name}**: przykładowe rekordy syntetyczne")
                st.dataframe(r["dane"].head(5))

# ---------- 3. Wyniki ----------
with tab_results:
    if "results" not in state:
        st.info("Najpierw wygeneruj dane w zakładce 2.")
    else:
        st.subheader("Tabela porównawcza algorytmów")
        st.dataframe(state.table.style.format("{:.3f}"))
        st.download_button("Pobierz tabelę (CSV)", state.table.to_csv().encode("utf-8"),
                           "tabela_porownawcza.csv")

        name = st.selectbox("Szczegóły algorytmu", list(state.results))
        r = state.results[name]
        train = state.prepared["train"]
        types = state.prepared["types"]

        st.subheader("Podobieństwo statystyczne")
        st.dataframe(r["podobienstwo"]["testy"], hide_index=True)
        column = st.selectbox("Kolumna do porównania", list(types))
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

        st.subheader("Ochrona prywatności")
        priv = r["prywatnosc"]
        c1, c2, c3 = st.columns(3)
        c1.metric("DCR syntetyczne / kontrolne",
                  f"{priv['DCR_syntetyczne']:.3f} / {priv['DCR_kontrolne']:.3f}")
        c2.metric("Kopie rekordów", f"{priv['kopie_proc']:.1f}%")
        c3.metric("AUC ataku MIA", f"{priv['MIA_AUC']:.3f}")
        st.caption("DCR syntetycznych nie powinno być wyraźnie mniejsze niż DCR kontrolnych. "
                   "AUC ataku bliskie 0,5 oznacza, że atakujący zgaduje losowo.")

        st.download_button("Pobierz dane syntetyczne (CSV)",
                           r["dane"].to_csv(index=False).encode("utf-8"),
                           f"syntetyczne_{name.replace(' ', '_')}.csv")