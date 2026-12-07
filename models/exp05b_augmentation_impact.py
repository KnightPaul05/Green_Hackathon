"""Essai 05b : impact de chaque augmentation sur des modèles simples.

Protocole (même hold-out de 5 000 textes pour tout le monde) :
  - référence : modèle entraîné sur les 20 000 originaux seuls
  - + une méthode : originaux + variantes de cette méthode
  - + toutes : originaux + variantes de toutes les méthodes disponibles
Équité : chaque méthode n'augmente que le même groupe d'originaux (le plus petit sous-ensemble
--limit utilisé à l'exp05a, les sous-ensembles étant emboîtés).

Trois modèles simples, de nature différente, pour voir si les conclusions se généralisent :
  - tfidf_logreg : n-grammes de caractères + régression logistique (surface du texte)
  - potion_xgb   : embedding statique Model2Vec + XGBoost (forte capacité, sur-apprend)
  - e5_logreg    : embedding contextuel e5-small gelé + régression logistique (le plus « sémantique »)

L'écart avec la référence est testé par bootstrap apparié (IC à 95 %).

Usage, depuis la racine du repo :
    python models/exp05b_augmentation_impact.py [--models tfidf_logreg potion_xgb e5_logreg]
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import AUG_DIR, RESULTS_DIR, SEED, embed, fit_xgboost, load_split, paired_bootstrap, save_results
from exp05a_generate_augmentations import subset_indices

ALL_METHODS = ["eda", "char_noise", "mlm", "translation"]


def load_augmentations(train_df):
    """Variantes disponibles, restreintes au même groupe d'originaux pour toutes les méthodes."""
    methods, limits = [], []
    for m in ALL_METHODS:
        if (AUG_DIR / f"{m}.pkl").exists():
            methods.append(m)
            meta = RESULTS_DIR / f"exp05a_{m}.json"
            limits.append(json.loads(meta.read_text())["limit"] if meta.exists() else None)
    finite = [l for l in limits if l]
    pool_size = min(finite) if finite else None
    pool = set(train_df["id"].iloc[subset_indices(len(train_df), pool_size)])
    aug = {}
    for m in methods:
        a = pd.read_pickle(AUG_DIR / f"{m}.pkl")
        aug[m] = a[a["orig_id"].isin(pool)].reset_index(drop=True)
    print(f"groupe d'originaux augmentés : {len(pool)} | variantes : "
          + ", ".join(f"{m} {len(a)}" for m, a in aug.items()))
    return aug


# ---------------------------------------------------------------- les 3 modèles simples
def run_tfidf_logreg(texts, y, groups, is_orig, hold_texts):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=100_000,
                          sublinear_tf=True, dtype=np.float32)
    clf = LogisticRegression(max_iter=1000).fit(vec.fit_transform(texts), y)
    return clf.predict(vec.transform(hold_texts))


def make_embedding_runner(name, classifier):
    def run(texts, y, groups, is_orig, hold_texts, E_train, E_hold):
        if classifier == "xgb":
            clf = fit_xgboost(E_train, y, groups, is_orig)
        else:
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(E_train, y)
        return clf.predict(E_hold)
    run.embedding = name
    return run


MODELS = {
    "tfidf_logreg": run_tfidf_logreg,
    "potion_xgb": make_embedding_runner("potion", "xgb"),
    "e5_logreg": make_embedding_runner("e5", "logreg"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    args = parser.parse_args()

    df, train_df, hold_df = load_split()
    aug = load_augmentations(train_df)
    y_hold = hold_df["label"].values
    lang_df = pd.read_pickle(AUG_DIR / "langs.pkl")
    hold_lang = hold_df["id"].map(dict(zip(lang_df["id"], lang_df["lang"]))).values

    configs = {"référence": []} | {f"+ {m}": [m] for m in aug} | {"+ toutes": list(aug)}
    rows, per_lang = [], {}
    for model_name in args.models:
        run = MODELS[model_name]
        emb_name = getattr(run, "embedding", None)
        if emb_name:  # embeddings calculés une fois (cache disque), puis réutilisés par toutes les configs
            E_all = embed(emb_name, df["text"].tolist(), "original")
            pos = {i: p for p, i in enumerate(df["id"])}
            E_tr = E_all[[pos[i] for i in train_df["id"]]]
            E_ho = E_all[[pos[i] for i in hold_df["id"]]]
            E_aug = {m: embed(emb_name, a["text"].tolist(), f"aug_{m}") for m, a in aug.items()}

        preds = {}
        for config, methods in configs.items():
            parts = [train_df.assign(orig_id=train_df["id"], is_orig=True)] + \
                    [aug[m].assign(is_orig=False) for m in methods]
            tr = pd.concat(parts, ignore_index=True)
            kwargs = {}
            if emb_name:
                kwargs = {"E_train": np.vstack([E_tr] + [E_aug[m] for m in methods]), "E_hold": E_ho}
            t0 = time.perf_counter()
            preds[config] = run(tr["text"].tolist(), tr["label"].values, tr["orig_id"].values,
                                tr["is_orig"].values, hold_df["text"].tolist(), **kwargs)
            seconds = time.perf_counter() - t0
            acc = float((preds[config] == y_hold).mean())
            delta, low, high = paired_bootstrap(y_hold, preds["référence"], preds[config])
            verdict = "" if config == "référence" else ("↑ significatif" if low > 0 else
                                                        "↓ significatif" if high < 0 else "non significatif")
            rows.append({"modele": model_name, "config": config, "n_train": len(tr), "acc": round(acc, 4),
                         "delta_pts": round(100 * delta, 2), "ic95_pts": f"[{100 * low:+.2f}, {100 * high:+.2f}]",
                         "verdict": verdict, "train_s": round(seconds, 1)})
            print(f"{model_name:13s} {config:14s} n={len(tr):6d} acc={acc:.4f} "
                  f"Δ={100 * delta:+.2f} pts [{100 * low:+.2f}, {100 * high:+.2f}] {verdict}")

        # accuracy par langue : référence vs toutes les augmentations
        per_lang[model_name] = {
            lang: {"n": int((hold_lang == lang).sum()),
                   **{c: round(float((preds[c][hold_lang == lang] == y_hold[hold_lang == lang]).mean()), 4)
                      for c in configs}}
            for lang in sorted(set(hold_lang))
        }
        other = hold_lang != "eng_Latn"
        per_lang[model_name]["non-anglais"] = {"n": int(other.sum()), **{
            c: round(float((preds[c][other] == y_hold[other]).mean()), 4) for c in configs}}

    res = pd.DataFrame(rows)
    print("\n" + res.to_string(index=False))
    for model_name, table in per_lang.items():
        print(f"\nAccuracy par langue ({model_name}) :")
        print(pd.DataFrame(table).T.to_string())
    save_results("exp05b_augmentation_impact", {"resultats": rows, "par_langue": per_lang})


if __name__ == "__main__":
    main()
