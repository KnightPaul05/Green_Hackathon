"""Entraine le modele TF-IDF mots + caracteres sur tout le train et l'enregistre dans models/.

Lancement, depuis la racine du depot :
    uv run python entrainer_tfidf.py

L'entrainement n'est pas score : ce script n'est pas soumis.
"""

import csv
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

FICHIER_TRAIN = Path("data/train.csv")
DOSSIER_MODELE = Path("models/tfidf_mots_caracteres")
FICHIER_MODELE = DOSSIER_MODELE / "modele.joblib"


def lire_train():
    with FICHIER_TRAIN.open(newline="", encoding="utf-8") as fichier:
        lignes = list(csv.DictReader(fichier))
    textes = [ligne["text"] for ligne in lignes]
    labels = [int(ligne["label"]) for ligne in lignes]
    return textes, labels


def construire_modele():
    # Memes reglages que dans notebooks/02_comparaison_modeles.ipynb (84,3 % en validation)
    tfidf_mots = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    tfidf_caracteres = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300_000
    )
    return make_pipeline(make_union(tfidf_mots, tfidf_caracteres), LogisticRegression(C=4, max_iter=2000))


def main():
    textes, labels = lire_train()
    print(f"{len(textes)} textes d'entrainement")
    modele = construire_modele()
    modele.fit(textes, labels)
    DOSSIER_MODELE.mkdir(parents=True, exist_ok=True)
    joblib.dump(modele, FICHIER_MODELE, compress=3)
    taille_mo = FICHIER_MODELE.stat().st_size / 1e6
    print(f"Modele enregistre : {FICHIER_MODELE} ({taille_mo:.1f} Mo)")


if __name__ == "__main__":
    main()
