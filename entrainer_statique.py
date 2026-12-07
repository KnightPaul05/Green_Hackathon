"""Teste des embeddings statiques multilingues (model2vec) comme modele rapide.

Principe : un modele model2vec est un dictionnaire de vecteurs (un par token) distille
d'un transformer multilingue generique. Encoder un texte = decouper en tokens + moyenne
des vecteurs : pas de couche d'attention, pas de PyTorch, quelques secondes pour tout le test.
Le modele par defaut (potion-multilingual-128M) est generique, pas entraine a la securite.

Lancement, depuis la racine du depot :
    uv add --dev model2vec
    uv run python entrainer_statique.py

Compare, sur la validation (meme decoupage 80/20, graine 42) :
1. regression logistique sur les embeddings statiques ;
2. regression logistique sur TF-IDF + embeddings statiques concatenes ;
avec l'accuracy en anglais, hors anglais et l'estimation ponderee du test,
et le temps d'inference estime sur CPU.
"""

import argparse
import csv
import time
from pathlib import Path

import joblib
import numpy as np
from model2vec import StaticModel
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_union

from langues import PART_NON_ANGLAIS_TEST, est_anglais

FICHIER_TRAIN = Path("data/train.csv")
TAILLE_TEST = 11_500


def lire_arguments():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--modele", default="minishlab/potion-multilingual-128M")
    parseur.add_argument("--sortie", default="models/statique_multilingue")
    return parseur.parse_args()


def lire_donnees():
    with FICHIER_TRAIN.open(newline="", encoding="utf-8") as fichier:
        lignes = list(csv.DictReader(fichier))
    textes = [ligne["text"] for ligne in lignes]
    labels = [int(ligne["label"]) for ligne in lignes]
    return train_test_split(textes, labels, test_size=0.2, stratify=labels, random_state=42)


def rapport(nom, predictions, y_val, anglais, duree_test):
    correct = predictions == y_val
    acc_anglais, acc_autres = correct[anglais].mean(), correct[~anglais].mean()
    estimation = (1 - PART_NON_ANGLAIS_TEST) * acc_anglais + PART_NON_ANGLAIS_TEST * acc_autres
    print(
        f"{nom:<30} {correct.mean():>8.3f} {acc_anglais:>8.3f} {acc_autres:>11.3f} "
        f"{estimation:>12.3f} {duree_test:>12.1f}"
    )


def main():
    arguments = lire_arguments()
    dossier = Path(arguments.sortie)
    if not dossier.exists():
        StaticModel.from_pretrained(arguments.modele).save_pretrained(str(dossier))

    debut = time.perf_counter()
    encodeur = StaticModel.from_pretrained(str(dossier))
    duree_chargement = time.perf_counter() - debut

    textes_entr, textes_val, y_entr, y_val = lire_donnees()
    y_entr, y_val = np.array(y_entr), np.array(y_val)
    anglais = np.array([est_anglais(texte) for texte in textes_val])

    vecteurs_entr = encodeur.encode(textes_entr)
    debut = time.perf_counter()
    vecteurs_val = encodeur.encode(textes_val)
    duree_encodage_val = time.perf_counter() - debut
    print(f"Dimension des embeddings : {vecteurs_val.shape[1]}")
    print(f"Chargement {duree_chargement:.1f} s, encodage de la validation {duree_encodage_val:.1f} s\n")

    print(f"{'modele':<30} {'globale':>8} {'anglais':>8} {'hors angl.':>11} {'estim. test':>12} {'duree test s':>12}")

    # 1. Embeddings statiques seuls
    classifieur = LogisticRegression(C=4, max_iter=3000).fit(vecteurs_entr, y_entr)
    debut = time.perf_counter()
    predictions = classifieur.predict(vecteurs_val)
    duree = duree_chargement + (duree_encodage_val + time.perf_counter() - debut) * TAILLE_TEST / len(textes_val)
    rapport("statique seul", predictions, y_val, anglais, duree)
    joblib.dump(classifieur, dossier / "classifieur_seul.joblib")

    # 2. TF-IDF + embeddings statiques
    tfidf = make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300_000),
    )
    matrice_entr = hstack([tfidf.fit_transform(textes_entr), csr_matrix(vecteurs_entr)]).tocsr()
    classifieur_combine = LogisticRegression(C=4, max_iter=3000).fit(matrice_entr, y_entr)
    debut = time.perf_counter()
    matrice_val = hstack([tfidf.transform(textes_val), csr_matrix(encodeur.encode(textes_val))]).tocsr()
    predictions = classifieur_combine.predict(matrice_val)
    duree = duree_chargement + (time.perf_counter() - debut) * TAILLE_TEST / len(textes_val)
    rapport("TF-IDF + statique", predictions, y_val, anglais, duree)
    joblib.dump({"tfidf": tfidf, "classifieur": classifieur_combine}, dossier / "combine.joblib")

    print("\nReperes : TF-IDF 0,843 / 0,871 / 0,733 / 0,829 ; MiniLM 0,898 / 0,914 / 0,839 / 0,891")
    print("Durees mesurees sur ce PC, hors imports : indicatives seulement.")


if __name__ == "__main__":
    main()
