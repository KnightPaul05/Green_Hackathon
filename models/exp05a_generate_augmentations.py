"""Essai 05a : génère les augmentations des 20 000 textes de train (jamais du hold-out).

Une méthode par lancement, depuis la racine du repo :
    python models/exp05a_generate_augmentations.py langs          # à lancer en premier
    python models/exp05a_generate_augmentations.py eda
    python models/exp05a_generate_augmentations.py char_noise
    python models/exp05a_generate_augmentations.py mlm [--limit N]
    python models/exp05a_generate_augmentations.py translation [--limit N]

--limit N : n'augmente que N textes de train (pour les méthodes lentes sur CPU). Les sous-ensembles
            sont emboîtés : les 5 000 premiers d'une permutation fixe sont inclus dans les 8 000
            premiers, etc. On peut donc comparer les méthodes sur un même groupe d'originaux.

Sorties : data/augmented/langs.pkl   (id, lang) pour les 25 000 textes
          data/augmented/<méthode>.pkl (orig_id, method, text, label, src_lang, tgt_lang)
          results/exp05a_<méthode>.json    (nombre de variantes, durée)
"""

import argparse
import time

import numpy as np
import pandas as pd

from augmentations import augment_char_noise, augment_eda, augment_mlm, augment_translation, detect_languages
from common import AUG_DIR, SEED, load_split, save_results

METHODS = ["langs", "eda", "char_noise", "mlm", "translation"]


def subset_indices(n_total, limit):
    """Les `limit` premiers indices d'une permutation fixe (sous-ensembles emboîtés)."""
    perm = np.random.default_rng(SEED).permutation(n_total)
    return np.sort(perm[:limit] if limit else perm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=256, help="MLM/traduction : textes plus longs ignorés")
    args = parser.parse_args()

    df, train_df, _ = load_split()
    AUG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.method == "langs":  # sans label : on peut l'appliquer aux 25 000 textes
        langs = detect_languages(df["text"])
        pd.DataFrame({"id": df["id"], "lang": langs}).to_pickle(AUG_DIR / "langs.pkl")
        print(pd.Series(langs).value_counts().to_string())
        print(f"Détection de langue : {time.perf_counter() - t0:.0f} s")
        return

    lang_df = pd.read_pickle(AUG_DIR / "langs.pkl")
    lang_of = dict(zip(lang_df["id"], lang_df["lang"]))
    idx = subset_indices(len(train_df), args.limit)
    sub = train_df.iloc[idx].reset_index(drop=True)
    texts = sub["text"].tolist()
    langs = [lang_of[i] for i in sub["id"]]
    print(f"{args.method} : {len(texts)} textes à augmenter")

    target = {}
    if args.method == "eda":
        variants = augment_eda(texts, SEED)
    elif args.method == "char_noise":
        variants = augment_char_noise(texts, SEED + 1)
    elif args.method == "translation":
        variants, target = augment_translation(texts, langs, SEED + 2, max_tokens=args.max_tokens)
    else:
        variants = augment_mlm(texts, SEED + 3, max_tokens=args.max_tokens)
    seconds = time.perf_counter() - t0

    out = pd.DataFrame([{
        "orig_id": int(sub.at[i, "id"]),
        "method": args.method,
        "text": v,
        "label": int(sub.at[i, "label"]),
        "src_lang": langs[i],
        "tgt_lang": target.get(i, langs[i]),
    } for i, v in sorted(variants.items())])
    out.to_pickle(AUG_DIR / f"{args.method}.pkl")

    print(f"{len(out)} variantes pour {len(texts)} textes en {seconds:.0f} s "
          f"({1000 * seconds / len(texts):.1f} ms / texte)")
    for row in out.sample(min(3, len(out)), random_state=SEED).itertuples():
        orig = sub.loc[sub["id"] == row.orig_id, "text"].iloc[0]
        print(f"\n[label {row.label}] {orig[:150]!r}\n        → {row.text[:150]!r}")
    save_results(f"exp05a_{args.method}", {
        "method": args.method, "limit": args.limit, "max_tokens": args.max_tokens, "n_textes": len(texts),
        "n_variantes": len(out), "secondes": round(seconds, 1),
    })


if __name__ == "__main__":
    main()
