"""Essai 03 : à features identiques, quel classifieur est le meilleur ?

On calcule UNE SEULE FOIS les features d'exp01 (TF-IDF char 3-5 -> SVD 300),
puis on entraîne plusieurs classifieurs dessus :
  - HistGradientBoosting (sklearn) : mêmes réglages qu'exp01 -> doit redonner 0.8038
  - XGBoost
  - LogisticRegression (modèle linéaire, pour comparer)

Si tous plafonnent au même niveau, la limite vient des features, pas du classifieur.

Lancer depuis la racine du repo :
    python models/exp03_compare_classifiers.py
"""

import json
import pickle
import time
from pathlib import Path

import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

EXPERIMENT = "exp03_compare_classifiers"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "train.csv"
OUT_DIR = ROOT / "models" / EXPERIMENT
SEED = 42


def build_features():
    """Exactement l'embedding d'exp01."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                  max_features=100_000, sublinear_tf=True)),
        ("svd", TruncatedSVD(n_components=300, random_state=SEED)),
    ])


# --- Les classifieurs à comparer : chaque fonction reçoit (F, y) et renvoie un modèle entraîné ---

def fit_histgb(F, y):
    # Mêmes réglages qu'exp01
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                         early_stopping=True, random_state=SEED)
    return clf.fit(F, y)


def fit_xgboost(F, y):
    # XGBoost n'a pas de validation interne : on lui fournit un jeu d'early stopping
    # pris DANS le train (10 %), comme HistGB le fait en interne.
    # Utiliser la validation ici fausserait l'accuracy qu'on mesure ensuite dessus.
    F_tr, F_es, y_tr, y_es = train_test_split(F, y, test_size=0.1, stratify=y, random_state=SEED)
    clf = XGBClassifier(
        n_estimators=1000,        # plafond ; l'early stopping s'arrête avant
        learning_rate=0.1,
        max_depth=6,              # profondeur max de chaque arbre
        tree_method="hist",       # même idée de binning que HistGB
        early_stopping_rounds=10, # stop si la logloss du jeu ES ne baisse plus pendant 10 arbres
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,                # tous les cœurs du CPU
    )
    return clf.fit(F_tr, y_tr, eval_set=[(F_es, y_es)], verbose=False)


def fit_logreg(F, y):
    # Modèle linéaire : sensible à l'échelle des features -> on standardise d'abord
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return clf.fit(F, y)


CLASSIFIERS = {
    "HistGB (sklearn)": fit_histgb,
    "XGBoost": fit_xgboost,
    "LogisticRegression": fit_logreg,
}


def n_trees(clf):
    if hasattr(clf, "n_iter_"):           # HistGB
        return int(clf.n_iter_)
    if hasattr(clf, "best_iteration"):    # XGBoost (après early stopping)
        return int(clf.best_iteration) + 1
    return None                           # pas d'arbres


def main():
    df = pd.read_csv(DATA)
    X_train, X_val, y_train, y_val = train_test_split(
        df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=SEED
    )

    # --- Features : calculées une fois, partagées par tous les classifieurs ---
    features = build_features()
    t0 = time.perf_counter()
    F_train = features.fit_transform(X_train, y_train)
    embed_fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    F_val = features.transform(X_val)
    embed_ms = 1000 * (time.perf_counter() - t0) / len(X_val)
    print(f"Features : {F_train.shape[1]} dimensions | fit {embed_fit_s:.1f} s | "
          f"inférence {embed_ms:.3f} ms / texte\n")

    # --- Un classifieur après l'autre, sur exactement les mêmes features ---
    rows = []
    for name, fit in CLASSIFIERS.items():
        t0 = time.perf_counter()
        clf = fit(F_train, y_train)
        train_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        y_pred = clf.predict(F_val)
        infer_ms = 1000 * (time.perf_counter() - t0) / len(F_val)

        rows.append({
            "classifieur": name,
            "acc_train": accuracy_score(y_train, clf.predict(F_train)),
            "acc_val": accuracy_score(y_val, y_pred),
            "n_arbres": n_trees(clf),
            "train_s": train_s,
            "infer_ms_par_texte": infer_ms,
            "taille_Mo": len(pickle.dumps(clf)) / 1e6,
        })
        print(f"{name} : fait ({train_s:.1f} s)")

    results = pd.DataFrame(rows)
    print("\n" + results.round(4).to_string(index=False))
    print("\n(infer_ms_par_texte = classifieur seul ; ajouter "
          f"{embed_ms:.3f} ms / texte pour l'embedding)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps({
        "experiment": EXPERIMENT,
        "embedding_ms_per_text": round(embed_ms, 3),
        "classifiers": results.round(4).to_dict(orient="records"),
    }, indent=2, ensure_ascii=False))
    print(f"Métriques sauvegardées dans {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
