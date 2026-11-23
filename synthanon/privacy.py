"""Ocena ochrony prywatności: odległości rekordów (DCR) i atak MIA (etap 4)."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from synthanon.data import NUMERICAL

COPY_TOLERANCE = 1e-6  # odległość mniejsza od tej wartości oznacza kopię rekordu
TOP_CATEGORIES = 30  # rzadsze kategorie łączymy w jedną „inne”
MIN_ATTACK_RECORDS = 100  # przy mniejszym zbiorze kontrolnym wynik ataku byłby przypadkowy


def encode(frames: list[pd.DataFrame], types: dict,
           reference: pd.DataFrame) -> list[np.ndarray]:
    """Zamienia tabele na liczby, żeby można było liczyć odległości.

    Kolumny liczbowe skalujemy do przedziału [0, 1] według zakresu z danych
    referencyjnych, kategorie zamieniamy na kolumny 0/1 (one-hot).
    Wszystkie tabele kodujemy tak samo, dlatego robimy to razem.
    """
    numeric = [c for c, t in types.items() if t == NUMERICAL]
    categorical = [c for c, t in types.items() if t != NUMERICAL]
    low = reference[numeric].min()
    span = (reference[numeric].max() - low).replace(0, 1)
    median = reference[numeric].median()

    joined = pd.concat(frames, keys=range(len(frames)))
    num_part = ((joined[numeric].fillna(median) - low) / span).astype(float)
    cats = joined[categorical].astype(str)
    for col in categorical:
        top = reference[col].astype(str).value_counts().index[:TOP_CATEGORIES]
        cats[col] = cats[col].where(cats[col].isin(top), "inne")
    if categorical:
        cat_part = pd.get_dummies(cats, dtype=float)
    else:  # zbiór bez kolumn kategorycznych
        cat_part = pd.DataFrame(index=joined.index)
    encoded = pd.concat([num_part, cat_part], axis=1)
    return [encoded.xs(i).values for i in range(len(frames))]


def nearest_distances(points: np.ndarray, data: np.ndarray, k: int = 1) -> np.ndarray:
    """Odległości euklidesowe każdego punktu do k najbliższych rekordów z data."""
    model = NearestNeighbors(n_neighbors=k).fit(data)
    distances, _ = model.kneighbors(points)
    return distances


def dcr(train: pd.DataFrame, synth: pd.DataFrame, holdout: pd.DataFrame, types: dict) -> dict:
    """Odległość do najbliższego rekordu (DCR).

    Porównujemy, jak blisko rekordów uczących leżą rekordy syntetyczne
    i dla porównania rekordy kontrolne, których model nie widział.
    """
    tr, sy, ho = encode([train, synth, holdout], types, train)
    d_synth = nearest_distances(sy, tr)[:, 0]
    d_holdout = nearest_distances(ho, tr)[:, 0]
    return {
        "DCR_syntetyczne": float(np.median(d_synth)),
        "DCR_kontrolne": float(np.median(d_holdout)),
        "kopie_proc": float((d_synth < COPY_TOLERANCE).mean() * 100),
        "odleglosci_syntetyczne": d_synth,
        "odleglosci_kontrolne": d_holdout,
    }


def membership_attack(train: pd.DataFrame, synth: pd.DataFrame, holdout: pd.DataFrame,
                      types: dict, seed: int = 42) -> dict:
    """Symulowany atak wnioskowania o przynależności rekordu do zbioru (MIA).

    Atakujący ma dane syntetyczne i rekordy, o które pyta. Dla każdego rekordu
    liczy odległość do najbliższego rekordu syntetycznego i średnią do 5
    najbliższych. Las losowy uczy się na tej podstawie odróżniać rekordy, które
    były w zbiorze uczącym (członkowie), od rekordów kontrolnych.
    """
    n = min(len(holdout), len(train), 2000)
    if n < MIN_ATTACK_RECORDS:  # za mało rekordów, żeby wynik coś znaczył
        return {"MIA_AUC": float("nan"), "MIA_dokladnosc": float("nan")}
    members = train.sample(n, random_state=seed)
    non_members = holdout.sample(n, random_state=seed)
    candidates = pd.concat([members, non_members])
    labels = np.array([1] * n + [0] * n)

    cand, sy = encode([candidates, synth], types, synth)
    dist = nearest_distances(cand, sy, k=5)
    features = np.column_stack([dist[:, 0], dist.mean(axis=1)])

    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.3, random_state=seed, stratify=labels)
    attacker = RandomForestClassifier(n_estimators=200, random_state=seed)
    attacker.fit(x_train, y_train)
    proba = attacker.predict_proba(x_test)[:, 1]
    return {
        "MIA_AUC": float(roc_auc_score(y_test, proba)),
        "MIA_dokladnosc": float(accuracy_score(y_test, proba > 0.5)),
    }


def privacy_summary(train: pd.DataFrame, synth: pd.DataFrame, holdout: pd.DataFrame,
                    types: dict, seed: int = 42) -> dict:
    """Wszystkie miary prywatności razem."""
    result = dcr(train, synth, holdout, types)
    result.update(membership_attack(train, synth, holdout, types, seed))
    return result