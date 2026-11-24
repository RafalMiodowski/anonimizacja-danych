"""Interfejs aplikacji Synth-anon. Uruchomienie: python -m streamlit run app.py"""

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from synthanon.data import NUMERICAL, detect_column_types, detect_identifiers, load_csv
from synthanon.experiment import comparison_table, evaluate_algorithm, prepare, save_results
from synthanon.generators import ALGORITHMS, DEFAULT_PARAMS
from synthanon.privacy import MIN_ATTACK_RECORDS

MAX_SEED = 2**32 - 1  # największe ziarno, które przyjmują numpy i scikit-learn
CTGAN_PAC = 10  # CTGAN wymaga rozmiaru batcha podzielnego przez tę liczbę
MAX_BARS = 20  # na wykresie kategorii pokazujemy tyle najczęstszych
DUPLICATE_WARNING = 0.1  # ostrzegamy, gdy duplikaty to ponad 10% rekordów
REAL_COLOR, SYNTH_COLOR = "#2e7d6b", "#e8964a"  # kolory danych na wykresach
GPU_AVAILABLE = torch.cuda.is_available()  # karta graficzna NVIDIA z obsługą CUDA

# Kroki aplikacji: klucz, nazwa w menu, ikona, krótki opis.
STEPS = {
    "dane": ("1. Dane", ":material/upload_file:",
             "Wczytaj plik CSV, usuń identyfikatory i podziel dane."),
    "generowanie": ("2. Generowanie", ":material/model_training:",
                    "Wybierz algorytmy i wygeneruj dane syntetyczne."),
    "wyniki": ("3. Wyniki", ":material/monitoring:",
               "Porównaj algorytmy pod względem podobieństwa i prywatności."),
}

st.set_page_config(page_title="Synth-anon", page_icon=":material/shield_person:",
                   layout="wide")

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
JZalecane są obliczenia na procesorze (CPU), bo dają za każdym razem dokładnie
te same wyniki. Jeśli komputer ma kartę graficzną NVIDIA, CTGAN i TVAE mogą
liczyć na niej (GPU), co jest szybsze.
Wyniki zapisują się same w folderze „wyniki”.

**Krok 3. Wyniki**

Podobieństwo pokazuje, czy sztuczne dane mają podobne wartości i proporcje
jak prawdziwe. Wykres pokazuje obie wersje obok siebie.

Prywatność pokazuje, czy sztuczne rekordy nie są kopiami prawdziwych
i czy da się odgadnąć, kto był w danych. Wynik ataku blisko 0,5 oznacza,
że atakujący tylko zgaduje. To dobry wynik.

Tabelę i sztuczne dane możesz pobrać jako pliki CSV.

**Warto wiedzieć**

Kroki wybierasz w panelu po lewej. Przycisk „Zacznij od nowa” usuwa z aplikacji
plik, ustawienia i wyniki. Pliki w folderze „wyniki” zostają na dysku.

Dane nie są nigdzie wysyłane. Aplikacja działa na tym komputerze.
To samo ziarno i te same ustawienia pozwalają powtórzyć eksperyment.
"""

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


@st.dialog("Jak działa aplikacja", width="large")
def show_help():
    """Okno z opisem aplikacji dla osoby bez wiedzy technicznej."""
    st.markdown(HELP)


def request_reset():
    """Zaznacza prośbę o wyczyszczenie aplikacji (wykonaną na początku kolejnego przebiegu)."""
    state.reset_requested = True


def reset_app():
    """Czyści cały stan aplikacji: plik, ustawienia i wyniki."""
    resets = state.get("resets", 0) + 1
    state.clear()
    state.resets = resets  # nowy klucz czyści też pole wyboru pliku


@st.dialog("Zacząć od nowa?")
def confirm_reset():
    """Pyta o potwierdzenie przed wyczyszczeniem aplikacji."""
    st.write("Z aplikacji zostaną usunięte wczytany plik, ustawienia i wyniki. "
             "Pliki zapisane w folderze „wyniki” zostają na dysku.")
    c1, c2 = st.columns(2)
    if c1.button("Tak, zacznij od nowa", type="primary", key="reset_confirm",
                 width="stretch", on_click=request_reset):
        st.rerun()  # zamyka okno i odświeża całą aplikację
    if c2.button("Anuluj", key="reset_cancel", width="stretch"):
        st.rerun()


def go_to(step: str):
    """Przełącza krok aplikacji."""
    state.page = step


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

# Wartości domyślne pól. Trzymamy je w stanie sesji, żeby po przejściu do innego
# kroku i powrocie nie wracały do ustawień początkowych.
DEFAULTS = {
    "page": "dane", "train_pct": 70, "seed": 42, "max_rows": 50_000,
    "algorithms": list(ALGORITHMS), "gc_distribution": "beta",
    "device": "CPU",  # zalecane: w pełni powtarzalne wyniki
    **{f"{name}_epochs": DEFAULT_PARAMS[name]["epochs"] for name in ("CTGAN", "TVAE")},
    **{f"{name}_batch": DEFAULT_PARAMS[name]["batch_size"] for name in ("CTGAN", "TVAE")},
}
for key, value in DEFAULTS.items():
    state.setdefault(key, value)
# Streamlit usuwa wartości pól, których nie ma na bieżącej stronie.
# Przepisanie ich do samych siebie sprawia, że zostają zapamiętane.
for key in [*DEFAULTS, "drop"]:
    if key in state:
        state[key] = state[key]

# ---------- panel boczny ----------
with st.sidebar:
    st.markdown("## :material/shield_person: Synth-anon")
    st.caption("Anonimizacja danych tabelarycznych za pomocą danych syntetycznych")
    for step, (label, icon, _) in STEPS.items():
        st.button(label, icon=icon, key=f"nav_{step}", width="stretch",
                  type="primary" if state.page == step else "secondary",
                  on_click=go_to, args=(step,))

    st.divider()
    upload = state.get("upload")
    st.markdown(f":material/description: {upload['name'] if upload else 'brak pliku'}")
    if "prepared" in state:
        p = state.prepared
        st.markdown(f":material/check_circle: dane: {len(p['train'])} / {len(p['holdout'])}")
    if "results" in state:
        st.markdown(f":material/check_circle: wyniki: {', '.join(state.results)}")
    st.divider()
    if st.button("Zacznij od nowa", icon=":material/restart_alt:", key="reset",
                 width="stretch"):
        confirm_reset()

# ---------- nagłówek ----------
label, icon, description = STEPS[state.page]
title_col, help_col = st.columns([20, 1], vertical_alignment="center")
title_col.header(label[3:], anchor=False)
if help_col.button("", icon=":material/info:", key="pomoc", help="Jak działa aplikacja"):
    show_help()
st.caption(description)

# ---------- 1. Dane ----------
if state.page == "dane":
    file = st.file_uploader("Plik CSV", type="csv", key=f"plik_{state.get('resets', 0)}")
    stored = state.get("upload")
    if file is not None and (stored is None or (stored["name"], len(stored["data"]))
                             != (file.name, file.size)):
        # Zapamiętujemy plik, bo pole wyboru pliku znika przy zmianie kroku.
        state.upload = {"name": file.name, "data": file.getvalue()}
        st.rerun()  # odświeża panel boczny
    upload = state.get("upload")
    if upload is not None:
        if file is None:
            st.info(f"Wczytany plik: {upload['name']}. Aby zmienić dane, wgraj nowy plik.")
        try:
            df, types, suggested = read_file(upload["data"])
        except ValueError as error:
            st.error(f"Nie udało się wczytać pliku: {error}")
            state.pop("upload", None)
            st.stop()

        # Inny plik niż poprzednio: wcześniejsze ustawienia, dane i wyniki są nieaktualne.
        file_key = (upload["name"], len(upload["data"]))
        if state.get("file_key") != file_key:
            for key in ("prepared", "results", "table", "folder", "failed"):
                state.pop(key, None)
            state.file_key = file_key
            state.drop = list(suggested)

        st.subheader(f"Podgląd: {len(df)} wierszy, {df.shape[1]} kolumn", anchor=False)
        st.dataframe(df.head(10))
        types_col, ids_col = st.columns(2)
        with types_col:
            st.markdown("**Typy kolumn**")
            st.dataframe(pd.DataFrame({"kolumna": list(types), "typ": list(types.values())}),
                         hide_index=True)
        with ids_col:
            st.markdown("**Proponowane do usunięcia**")
            if suggested:
                for col, reason in suggested.items():
                    st.markdown(f"- `{col}` ({reason})")
            else:
                st.caption("Nie znaleziono kolumn z identyfikatorami.")

        with st.container(border=True):
            st.markdown("**Ustawienia**")
            drop = st.multiselect("Kolumny do usunięcia", list(df.columns), key="drop")
            c1, c2, c3 = st.columns(3)
            train_pct = c1.slider("Zbiór uczący [%]", 50, 90, step=5, key="train_pct")
            seed = c2.number_input("Ziarno", min_value=0, max_value=MAX_SEED, step=1,
                                   key="seed")
            max_rows = c3.number_input("Maks. liczba wierszy", 1000, 1_000_000, step=1000,
                                       key="max_rows")
            st.caption(f"Pozostałe {100 - train_pct}% to zbiór kontrolny do oceny prywatności.")
            if st.button("Przygotuj dane", type="primary", key="przygotuj"):
                try:
                    state.prepared = prepare(df, drop, seed=int(seed), max_rows=int(max_rows),
                                             train_size=train_pct / 100)
                    state.prepared_seed = int(seed)
                    state.name = upload["name"].rsplit(".", 1)[0]
                    for key in ("results", "table", "folder", "failed"):
                        state.pop(key, None)
                    st.rerun()  # odświeża panel boczny
                except ValueError as error:
                    st.error(str(error))

        if "prepared" in state:
            p = state.prepared
            report = p["raport"]
            st.success("Dane przygotowane. Przejdź do kroku 2.", icon=":material/check:")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Zbiór uczący", len(p["train"]), border=True)
            m2.metric("Zbiór kontrolny", len(p["holdout"]), border=True)
            m3.metric("Usunięte duplikaty", report["duplikaty"], border=True)
            m4.metric("Usunięte puste wiersze", report["puste_wiersze"], border=True)
            duplicates = report["duplikaty"]
            if duplicates > DUPLICATE_WARNING * (duplicates + report["liczba_wierszy"]):
                st.warning(f"Usunięto {duplicates} powtarzających się rekordów. Dane mają mało "
                           "różnych kombinacji wartości, więc wyniki mogą słabo oddawać "
                           "prawdziwy rozkład.")
            if len(p["holdout"]) < MIN_ATTACK_RECORDS:
                st.warning(f"Zbiór kontrolny ma mniej niż {MIN_ATTACK_RECORDS} rekordów. "
                           "Atak MIA nie zostanie policzony, a DCR kontrolne będzie mało "
                           "dokładne. Zmniejsz udział zbioru uczącego albo użyj większego pliku.")
            with st.expander("Raport z przygotowania danych"):
                st.json(report)

# ---------- 2. Generowanie ----------
elif state.page == "generowanie":
    if "prepared" not in state:
        st.info("Najpierw przygotuj dane w kroku 1.")
    else:
        chosen = st.multiselect("Algorytmy", list(ALGORITHMS), key="algorithms")
        device = st.radio("Obliczenia CTGAN i TVAE", ["CPU", "GPU"], key="device",
                          horizontal=True, disabled=not GPU_AVAILABLE,
                          help="CPU (zalecane) daje w pełni powtarzalne wyniki. GPU liczy "
                               "szybciej. Gaussian Copula zawsze liczy na procesorze.")
        if not GPU_AVAILABLE:
            st.caption("Nie wykryto karty graficznej NVIDIA, obliczenia idą na procesorze.")
        params = {}
        with st.expander("Parametry"):
            distribution = st.selectbox("Gaussian Copula – rozkład",
                                        ["beta", "norm", "uniform", "truncnorm", "gamma", "gaussian_kde"],
                                        key="gc_distribution")
            params["Gaussian Copula"] = {"default_distribution": distribution}
            for name in ["CTGAN", "TVAE"]:
                c1, c2 = st.columns(2)
                epochs = c1.number_input(f"{name} – epoki", 1, 2000, key=f"{name}_epochs")
                batch = c2.number_input(f"{name} – batch", 10, 5000, step=10,
                                        key=f"{name}_batch")
                params[name] = {"epochs": int(epochs), "batch_size": int(batch),
                                "enable_gpu": device == "GPU"}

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
                    results[name] = evaluate_algorithm(name, state.prepared, params.get(name, {}),
                                                       state.prepared_seed)
                except Exception as error:  # błąd jednego algorytmu nie przerywa pozostałych
                    failed[name] = str(error)
            progress.progress(1.0, "Gotowe")
            state.failed = failed

            for key in ("results", "table", "folder"):
                state.pop(key, None)
            if results:
                state.results = results
                state.table = comparison_table(results)
                settings = {"plik": state.name, "algorytmy": list(results),
                            "parametry": params, "obliczenia": device,
                            "ziarno": state.prepared_seed,
                            "przygotowanie": state.prepared["raport"], "bledy": failed}
                state.folder = save_results(results, state.table, settings, state.name)
            st.rerun()  # odświeża panel boczny

        for name, error in state.get("failed", {}).items():
            st.error(f"{name}: nie udało się wygenerować danych ({error})")
        if "results" in state:
            st.success(f"Zapisano w: {state.folder}. Przejdź do kroku 3.",
                       icon=":material/check:")
            tabs = st.tabs(list(state.results))
            for tab, (name, r) in zip(tabs, state.results.items()):
                with tab:
                    st.caption(f"Pierwsze rekordy syntetyczne, czas uczenia "
                               f"{r['czas_s']:.1f} s")
                    st.dataframe(r["dane"].head(5))

# ---------- 3. Wyniki ----------
else:
    if "results" not in state:
        st.info("Najpierw wygeneruj dane w kroku 2.")
    else:
        st.subheader("Porównanie algorytmów", anchor=False)
        st.dataframe(state.table.style.format("{:.3f}", na_rep="–"))
        c1, c2 = st.columns([1, 4])
        c1.download_button("Pobierz tabelę", state.table.to_csv().encode("utf-8-sig"),
                           "tabela_porownawcza.csv", icon=":material/download:")
        with c2.expander("Opis algorytmów i miar"):
            st.markdown(EXPLANATION)

        train = state.prepared["train"]
        types = state.prepared["types"]
        c1, c2 = st.columns(2)
        name = c1.selectbox("Algorytm", list(state.results))
        column = c2.selectbox("Kolumna", list(types))
        r = state.results[name]

        st.subheader("Podobieństwo", anchor=False)
        chart_col, tests_col = st.columns([3, 2])
        with chart_col:
            comparison_chart(train[column], r["dane"][column], types[column] == NUMERICAL)
        with tests_col:
            tests = r["podobienstwo"]["testy"].style.format(
                {"statystyka": "{:.4f}", "p": lambda v: "<0.0001" if v < 0.0001 else f"{v:.4f}"},
                na_rep="–")
            st.dataframe(tests, hide_index=True)

        st.subheader("Prywatność", anchor=False)
        priv = r["prywatnosc"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("DCR syntetyczne / kontrolne",
                  f"{priv['DCR_syntetyczne']:.3f} / {priv['DCR_kontrolne']:.3f}", border=True)
        c2.metric("Kopie", f"{priv['kopie_proc']:.1f}%", border=True)
        c3.metric("AUC ataku MIA", f"{priv['MIA_AUC']:.3f}".replace("nan", "–"), border=True)
        c4.metric("Dokładność ataku MIA",
                  f"{priv['MIA_dokladnosc']:.3f}".replace("nan", "–"), border=True)

        st.download_button("Pobierz dane syntetyczne",
                           r["dane"].to_csv(index=False).encode("utf-8-sig"),
                           f"syntetyczne_{name.replace(' ', '_')}.csv",
                           icon=":material/download:")