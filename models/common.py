"""Outils partagés par les essais exp05 et suivants.

- load_split()        : données + hold-out identique à exp01-exp04 (empreinte vérifiée)
- paired_bootstrap()  : écart d'accuracy entre deux modèles sur les MÊMES textes, avec IC à 95 %
- embed()             : embeddings Model2Vec / e5 avec cache disque (data/embeddings/)
- fit_xgboost()       : XGBoost avec early stopping sur des textes originaux jamais vus
"""

import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "train.csv"
AUG_DIR = ROOT / "data" / "augmented"
EMB_DIR = ROOT / "data" / "embeddings"
RESULTS_DIR = ROOT / "results"
SEED = 42
HOLDOUT_MD5 = "81bfb00f00958bad3f85a44426c701f5"  # ids triés du hold-out d'exp01-exp04


def load_split():
    """Renvoie (df complet, train 20 000, hold-out 5 000), dans l'ordre de train.csv."""
    df = pd.read_csv(DATA)
    _, holdout_ids = train_test_split(df["id"], test_size=0.2, stratify=df["label"], random_state=SEED)
    md5 = hashlib.md5(",".join(map(str, sorted(holdout_ids))).encode()).hexdigest()
    assert md5 == HOLDOUT_MD5, "Hold-out différent de celui d'exp01 (version de scikit-learn ?)"
    is_hold = df["id"].isin(set(holdout_ids))
    return df, df[~is_hold].reset_index(drop=True), df[is_hold].reset_index(drop=True)


def paired_bootstrap(y, pred_ref, pred_new, n_boot=2000, seed=SEED):
    """Écart d'accuracy (new - ref) et son intervalle de confiance à 95 %.

    On rééchantillonne les TEXTES (avec remise) et on recalcule l'écart sur chaque échantillon.
    Les deux modèles étant évalués sur les mêmes textes, les difficultés communes s'annulent :
    l'intervalle est bien plus étroit que celui de chaque accuracy prise séparément.
    """
    diff = (np.asarray(pred_new) == y).astype(np.float32) - (np.asarray(pred_ref) == y)
    rng = np.random.default_rng(seed)
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    low, high = np.percentile(boots, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


# ---------------------------------------------------------------- embeddings
_MODELS = {}


def _encoder(name):
    if name not in _MODELS:
        if name == "potion":
            from model2vec import StaticModel
            _MODELS[name] = StaticModel.from_pretrained("minishlab/potion-multilingual-128M")
        elif name == "e5":
            from sentence_transformers import SentenceTransformer
            _MODELS[name] = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
        else:
            raise ValueError(name)
    return _MODELS[name]


def embed(name, texts, cache_key=None):
    """Embeddings normalisés (norme 1). Avec cache_key : lus/écrits dans data/embeddings/.

    Le nom du cache contient une empreinte des textes : si les textes changent, on recalcule.
    """
    cache = None
    if cache_key:
        digest = hashlib.md5("\x00".join(texts).encode()).hexdigest()[:8]
        cache = EMB_DIR / f"{name}__{cache_key}_{digest}.joblib"
    if cache is not None and cache.exists():
        return joblib.load(cache)
    model = _encoder(name)
    t0 = time.perf_counter()
    if name == "potion":
        E = model.encode(list(texts))
    else:  # e5 attend le préfixe "query: "
        E = model.encode(["query: " + t for t in texts], batch_size=64, show_progress_bar=len(texts) > 1000)
    E = np.asarray(E, dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    if cache is not None:
        EMB_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(E, cache)
        print(f"  {name} : {len(texts)} textes encodés en {time.perf_counter() - t0:.0f} s → {cache.name}")
    return E


# ---------------------------------------------------------------- classifieur
def fit_xgboost(X, y, groups, is_original, seed=SEED):
    """XGBoost avec early stopping sur 10 % des textes ORIGINAUX, exclus de l'entraînement
    avec toutes leurs variantes augmentées (sinon l'early stopping verrait des quasi-copies
    de textes d'entraînement et s'arrêterait trop tard).

    groups      : id du texte d'origine de chaque ligne (une variante a l'id de son original)
    is_original : True pour les textes originaux, False pour les variantes augmentées
    """
    from xgboost import XGBClassifier

    groups, is_original = np.asarray(groups), np.asarray(is_original)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    es_groups = set(rng.choice(uniq, size=len(uniq) // 10, replace=False).tolist())
    in_es = np.isin(groups, list(es_groups))
    fit_rows, es_rows = ~in_es, in_es & is_original
    clf = XGBClassifier(n_estimators=1000, learning_rate=0.1, max_depth=6, tree_method="hist",
                        early_stopping_rounds=10, eval_metric="logloss", random_state=seed, n_jobs=-1)
    clf.fit(X[fit_rows], y[fit_rows], eval_set=[(X[es_rows], y[es_rows])], verbose=False)
    return clf


def save_results(name, payload):
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")  # Windows : cp1252 par défaut
    print(f"Résultats sauvegardés dans {path.relative_to(ROOT)}")
