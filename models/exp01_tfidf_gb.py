"""Essai 01 : TF-IDF (n-grammes de caractères) -> SVD -> Gradient Boosting.

Baseline la plus simple possible : 100 % scikit-learn, CPU, aucun téléchargement.

Étapes :
  1. Charger data/train.csv
  2. Split stratifié train / validation (80 / 20)
  3. Embedding : TF-IDF sur n-grammes de caractères (vecteur creux),
     puis TruncatedSVD pour obtenir un vecteur dense de 300 dimensions
  4. Classifieur : HistGradientBoostingClassifier
  5. Évaluation sur la validation : accuracy, matrice de confusion, temps d'inférence
  6. Ré-entraînement sur les 25 000 exemples, puis sauvegarde du pipeline complet

Lancer depuis la racine du repo :
    python models/exp01_tfidf_gb.py
"""

import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

EXPERIMENT = "exp01_tfidf_gb"
ROOT = Path(__file__).resolve().parent.parent  # racine du repo
DATA = ROOT / "data" / "train.csv"
OUT_DIR = ROOT / "models" / EXPERIMENT  # un dossier de sortie par essai
SEED = 42  # même graine partout : les résultats sont reproductibles


def build_pipeline():
    return Pipeline([
        # 1) Texte -> vecteur creux : un poids TF-IDF par n-gramme de caractères
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb",   # n-grammes de caractères, pris à l'intérieur des mots
            ngram_range=(3, 5),   # de 3 à 5 caractères : "bom", "bomb", "bombe"...
            min_df=3,             # ignore les n-grammes présents dans moins de 3 textes
            max_features=100_000, # garde les 100 000 n-grammes les plus fréquents
            sublinear_tf=True,    # 1 + log(tf) au lieu de tf : atténue les répétitions
        )),
        # 2) Vecteur creux (100 000 dim.) -> vecteur dense (300 dim.)
        ("svd", TruncatedSVD(n_components=300, random_state=SEED)),
        # 3) Gradient boosting sur ces 300 features
        ("gb", HistGradientBoostingClassifier(
            max_iter=300,         # nombre maximal d'arbres (itérations de boosting)
            learning_rate=0.1,    # poids de chaque nouvel arbre
            early_stopping=True,  # s'arrête quand un val interne (10 %) ne progresse plus
            random_state=SEED,
        )),
    ])


def main():
    # --- 1. Données ---
    df = pd.read_csv(DATA)
    X, y = df["text"], df["label"]

    # --- 2. Split : stratify=y garde 50/50 safe/unsafe dans chaque partie ---
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"train : {len(X_train)} | validation : {len(X_val)}")

    # --- 3 + 4. Embedding + classifieur, entraînés d'un bloc ---
    pipe = build_pipeline()
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_s = time.perf_counter() - t0
    print(f"Entraînement : {train_s:.1f} s ({pipe['gb'].n_iter_} arbres)")

    # --- 5. Évaluation ---
    t0 = time.perf_counter()
    y_pred = pipe.predict(X_val)
    infer_s = time.perf_counter() - t0
    acc = accuracy_score(y_val, y_pred)
    infer_ms = 1000 * infer_s / len(X_val)

    print(f"\nAccuracy validation : {acc:.4f}")
    print(f"Inférence : {infer_s:.2f} s pour {len(X_val)} textes ({infer_ms:.3f} ms / texte)")
    print("\nMatrice de confusion (lignes = vrai, colonnes = prédit, ordre safe/unsafe) :")
    print(confusion_matrix(y_val, y_pred))
    print(classification_report(y_val, y_pred, target_names=["safe", "unsafe"], digits=4))

    # --- 6. Modèle final : mêmes réglages, mais entraîné sur 100 % des données ---
    print("Ré-entraînement sur les 25 000 exemples...")
    pipe.fit(X, y)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, OUT_DIR / "model.joblib")
    metrics = {
        "experiment": EXPERIMENT,
        "val_accuracy": round(acc, 4),
        "train_seconds": round(train_s, 1),
        "infer_ms_per_text": round(infer_ms, 3),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Modèle et métriques sauvegardés dans {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
