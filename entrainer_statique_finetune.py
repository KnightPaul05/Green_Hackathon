"""Fine-tune les embeddings statiques multilingues (model2vec) directement sur la tache.

Difference avec entrainer_statique.py : la, les vecteurs etaient figes et seule une
regression logistique apprenait. Ici, les vecteurs de chaque token ET une petite tete
de classification sont entraines ensemble sur les labels. A l'inference, le modele reste
un dictionnaire de vecteurs + une petite tete : pas d'attention, pas de PyTorch.

Lancement, depuis la racine du depot (GPU conseille, quelques minutes) :
    uv add --dev "model2vec[train]"
    uv run python entrainer_statique_finetune.py

Compare sur la validation (meme decoupage 80/20, graine 42), par langue :
1. le modele statique fine-tune seul ;
2. la moyenne de ses probabilites avec celles de la TF-IDF (ensemble bon marche).
Le modele est enregistre dans models/statique_finetune (utilisable sans PyTorch).
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from model2vec.inference import StaticModelPipeline
from model2vec.train import StaticModelForClassification
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline, make_union

from langues import PART_NON_ANGLAIS_TEST, est_anglais

FICHIER_TRAIN = Path("data/train.csv")
TAILLE_TEST = 11_500


def lire_arguments():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--modele", default="models/statique_multilingue")
    parseur.add_argument("--sortie", default="models/statique_finetune")
    parseur.add_argument("--taux-apprentissage", type=float, default=1e-3)
    parseur.add_argument("--couches", type=int, default=1, help="couches cachees de la tete")
    parseur.add_argument("--max-epoques", type=int, default=20)
    return parseur.parse_args()


def lire_donnees():
    with FICHIER_TRAIN.open(newline="", encoding="utf-8") as fichier:
        lignes = list(csv.DictReader(fichier))
    textes = [ligne["text"] for ligne in lignes]
    labels = [int(ligne["label"]) for ligne in lignes]
    return train_test_split(textes, labels, test_size=0.2, stratify=labels, random_state=42)


def rapport(nom, probas, y_val, anglais, duree_test=None):
    correct = (probas > 0.5) == y_val
    acc_anglais, acc_autres = correct[anglais].mean(), correct[~anglais].mean()
    estimation = (1 - PART_NON_ANGLAIS_TEST) * acc_anglais + PART_NON_ANGLAIS_TEST * acc_autres
    duree = f"{duree_test:>12.1f}" if duree_test is not None else f"{'':>12}"
    print(f"{nom:<30} {correct.mean():>8.3f} {acc_anglais:>8.3f} {acc_autres:>11.3f} {estimation:>12.3f} {duree}")


def main():
    arguments = lire_arguments()
    textes_entr, textes_val, y_entr, y_val_liste = lire_donnees()
    y_val = np.array(y_val_liste)
    anglais = np.array([est_anglais(texte) for texte in textes_val])

    # Point de depart : le modele telecharge par entrainer_statique.py
    modele = StaticModelForClassification.from_pretrained(path=arguments.modele, n_layers=arguments.couches)
    # Attention : la validation sert aussi a l'arret anticipe, le chiffre est donc un peu optimiste
    modele.fit(
        textes_entr,
        y_entr,
        X_val=textes_val,
        y_val=y_val_liste,
        learning_rate=arguments.taux_apprentissage,
        max_epochs=arguments.max_epoques,
    )
    modele.to_pipeline().save_pretrained(arguments.sortie)

    # Rechargement comme a l'inference : sans PyTorch
    debut = time.perf_counter()
    pipeline = StaticModelPipeline.from_pretrained(arguments.sortie)
    duree_chargement = time.perf_counter() - debut
    debut = time.perf_counter()
    p_statique = pipeline.predict_proba(textes_val)[:, 1]
    duree_test = duree_chargement + (time.perf_counter() - debut) * TAILLE_TEST / len(textes_val)

    tfidf = make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300_000),
        ),
        LogisticRegression(C=4, max_iter=2000),
    ).fit(textes_entr, y_entr)
    p_tfidf = tfidf.predict_proba(textes_val)[:, 1]

    print(f"\n{'modele':<30} {'globale':>8} {'anglais':>8} {'hors angl.':>11} {'estim. test':>12} {'duree test s':>12}")
    rapport("statique fine-tune", p_statique, y_val, anglais, duree_test)
    rapport("moyenne statique + TF-IDF", (p_statique + p_tfidf) / 2, y_val, anglais)
    print("\nReperes : TF-IDF 0,843 / 0,871 / 0,733 / 0,829 ; MiniLM 0,898 / 0,914 / 0,839 / 0,891")
    print("Correction observee entre estimation et test reel : environ -4,5 points.")


if __name__ == "__main__":
    main()
