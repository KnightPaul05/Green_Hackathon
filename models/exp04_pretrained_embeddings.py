"""Essai 04 : embeddings pré-entraînés + classifieur.

Même protocole qu'exp03 (même split, mêmes classifieurs), mais on remplace
TF-IDF + SVD par un embedding pré-entraîné :
  - model2vec : minishlab/potion-multilingual-128M (embeddings statiques)
  - minilm    : sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (transformer)
  - e5        : intfloat/multilingual-e5-small (transformer)

Les embeddings sont calculés une fois puis mis en cache dans data/embeddings/
(fichiers .joblib, déjà ignorés par git) : relancer le script ne recalcule rien.

Usage, depuis la racine du repo, un embedding par lancement :
    python models/exp04_pretrained_embeddings.py model2vec
    python models/exp04_pretrained_embeddings.py minilm
    python models/exp04_pretrained_embeddings.py e5
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Mêmes classifieurs, mêmes réglages qu'exp03 : on ne fait varier QUE l'embedding.
# (Python trouve exp03 car le dossier du script lancé, models/, est dans sys.path.)
from exp03_compare_classifiers import fit_logreg, fit_xgboost

EXPERIMENT = "exp04_pretrained_embeddings"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "train.csv"
CACHE_DIR = ROOT / "data" / "embeddings"
OUT_DIR = ROOT / "models" / EXPERIMENT
SEED = 42

EMBEDDINGS = {
    "model2vec": {"hf_id": "minishlab/potion-multilingual-128M", "kind": "model2vec"},
    "minilm": {"hf_id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
               "kind": "sentence-transformers", "prefix": ""},
    # E5 a été entraîné avec des préfixes : "query: " est celui conseillé pour la classification
    "e5": {"hf_id": "intfloat/multilingual-e5-small",
           "kind": "sentence-transformers", "prefix": "query: "},
}


def load_model(cfg):
    """Charge le modèle (le télécharge la première fois) et compte ses paramètres."""
    if cfg["kind"] == "model2vec":
        from model2vec import StaticModel
        model = StaticModel.from_pretrained(cfg["hf_id"])
        n_params = model.embedding.size  # une table (vocabulaire x dimension)
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(cfg["hf_id"], device="cpu")
        n_params = sum(p.numel() for p in model.parameters())
    return model, n_params


def encode(model, cfg, texts):
    if cfg["kind"] == "model2vec":
        return model.encode(texts, show_progress_bar=True)
    return model.encode(
        [cfg["prefix"] + t for t in texts],
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,  # vecteurs de norme 1, comme à l'entraînement d'E5/MiniLM
    )


def get_embeddings(name, texts):
    """Renvoie les embeddings des 25 000 textes, depuis le cache si possible."""
    cache = CACHE_DIR / f"{name}.joblib"
    if cache.exists():
        print(f"Embeddings lus depuis le cache {cache.relative_to(ROOT)}")
        return joblib.load(cache)

    cfg = EMBEDDINGS[name]
    t0 = time.perf_counter()
    model, n_params = load_model(cfg)
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    E = encode(model, cfg, texts)
    encode_s = time.perf_counter() - t0

    out = {
        "E": np.asarray(E, dtype=np.float32),
        "n_params": int(n_params),
        "load_s": load_s,
        "encode_ms_per_text": 1000 * encode_s / len(texts),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(out, cache)
    return out


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in EMBEDDINGS:
        sys.exit(f"Usage : python {Path(__file__).name} {{{'|'.join(EMBEDDINGS)}}}")
    name = sys.argv[1]

    df = pd.read_csv(DATA)
    texts, y = df["text"].tolist(), df["label"].to_numpy()

    # Pas de fuite de données ici : le modèle pré-entraîné n'apprend rien sur nos textes,
    # on peut donc encoder les 25 000 textes avant le split.
    emb = get_embeddings(name, texts)
    E = emb["E"]
    print(f"{name} : {E.shape[1]} dimensions | {emb['n_params'] / 1e6:.0f} M paramètres "
          f"(~{4 * emb['n_params'] / 1e6:.0f} Mo en float32) | "
          f"encodage {emb['encode_ms_per_text']:.3f} ms / texte\n")

    # Même split qu'exp01/exp03 : il ne dépend que de y, de test_size et de la seed
    idx_train, idx_val = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED
    )
    E_train, E_val, y_train, y_val = E[idx_train], E[idx_val], y[idx_train], y[idx_val]

    rows = []
    for clf_name, fit in {"XGBoost": fit_xgboost, "LogisticRegression": fit_logreg}.items():
        t0 = time.perf_counter()
        clf = fit(E_train, y_train)
        train_s = time.perf_counter() - t0
        rows.append({
            "classifieur": clf_name,
            "acc_train": accuracy_score(y_train, clf.predict(E_train)),
            "acc_val": accuracy_score(y_val, clf.predict(E_val)),
            "train_s": train_s,
        })
        print(f"{clf_name} : fait ({train_s:.1f} s)")

    results = pd.DataFrame(rows)
    print("\n" + results.round(4).to_string(index=False))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"metrics_{name}.json").write_text(json.dumps({
        "experiment": EXPERIMENT,
        "embedding": EMBEDDINGS[name]["hf_id"],
        "dim": int(E.shape[1]),
        "n_params": emb["n_params"],
        "encode_ms_per_text": round(emb["encode_ms_per_text"], 3),
        "classifiers": results.round(4).to_dict(orient="records"),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
