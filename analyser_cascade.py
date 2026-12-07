"""Compare TF-IDF et MiniLM fine-tune par langue, puis simule une cascade.

Lancement, depuis la racine du depot, apres entrainer_minilm.py :
    uv run python analyser_cascade.py

Ce que le script fait, sur la validation (meme decoupage 80/20, graine 42) :
1. reentraine la TF-IDF sur les 80 % d'entrainement (le modele de models/ a vu toute la base) ;
2. calcule les probabilites de la TF-IDF et du MiniLM pour chaque texte de validation ;
3. donne l'accuracy en anglais, hors anglais, et l'estimation ponderee 70/30 du test ;
4. simule la cascade : la TF-IDF garde les textes ou elle est sure d'elle,
   le MiniLM ne traite que les cas incertains. Pour chaque seuil : part envoyee
   au MiniLM et accuracy obtenue.

Les probabilites sont enregistrees dans resultats/probas_validation.csv pour d'autres analyses.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline, make_union
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from langues import PART_NON_ANGLAIS_TEST, est_anglais

FICHIER_TRAIN = Path("data/train.csv")
DOSSIER_MINILM = Path("models/minilm_finetune")
DOSSIER_RESULTATS = Path("resultats")
MAX_TOKENS = 128
SEUILS_CONFIANCE = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]


def lire_donnees():
    with FICHIER_TRAIN.open(newline="", encoding="utf-8") as fichier:
        lignes = list(csv.DictReader(fichier))
    textes = [ligne["text"] for ligne in lignes]
    labels = [int(ligne["label"]) for ligne in lignes]
    return train_test_split(textes, labels, test_size=0.2, stratify=labels, random_state=42)


def probas_tfidf(textes_entr, y_entr, textes_val):
    modele = make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300_000),
        ),
        LogisticRegression(C=4, max_iter=2000),
    )
    modele.fit(textes_entr, y_entr)
    return modele.predict_proba(textes_val)[:, 1]


@torch.inference_mode()
def probas_minilm(textes_val, dossier=DOSSIER_MINILM):
    peripherique = "cuda" if torch.cuda.is_available() else "cpu"
    tokeniseur = AutoTokenizer.from_pretrained(dossier)
    modele = AutoModelForSequenceClassification.from_pretrained(dossier, use_kernels=False)
    modele = modele.to(peripherique).eval()
    probas = []
    for depart in range(0, len(textes_val), 128):
        lot = textes_val[depart : depart + 128]
        entrees = tokeniseur(lot, truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt")
        entrees = {cle: valeur.to(peripherique) for cle, valeur in entrees.items()}
        probas.append(modele(**entrees).logits.softmax(-1)[:, 1].float().cpu().numpy())
    return np.concatenate(probas)


def accuracies(correct, anglais):
    acc_anglais = correct[anglais].mean()
    acc_autres = correct[~anglais].mean()
    estimation_test = (1 - PART_NON_ANGLAIS_TEST) * acc_anglais + PART_NON_ANGLAIS_TEST * acc_autres
    return correct.mean(), acc_anglais, acc_autres, estimation_test


def afficher_ligne(nom, valeurs):
    globale, acc_anglais, acc_autres, estimation = valeurs
    print(f"{nom:<28} {globale:>8.3f} {acc_anglais:>8.3f} {acc_autres:>11.3f} {estimation:>15.3f}")


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--modele", default=str(DOSSIER_MINILM), help="dossier du transformer fine-tune")
    dossier = Path(parseur.parse_args().modele)

    textes_entr, textes_val, y_entr, y_val = lire_donnees()
    y_val = np.array(y_val)
    anglais = np.array([est_anglais(texte) for texte in textes_val])
    print(f"Validation : {len(textes_val)} textes, dont {(~anglais).mean():.0%} hors anglais (test : 30 %)\n")

    print("Entrainement de la TF-IDF sur les 80 %...")
    p_tfidf = probas_tfidf(textes_entr, y_entr, textes_val)
    print(f"Prediction de {dossier}...")
    p_minilm = probas_minilm(textes_val, dossier)

    print(f"\n{'modele':<28} {'globale':>8} {'anglais':>8} {'hors angl.':>11} {'estim. test':>15}")
    afficher_ligne("TF-IDF mots + caracteres", accuracies((p_tfidf > 0.5) == y_val, anglais))
    afficher_ligne(dossier.name[:28], accuracies((p_minilm > 0.5) == y_val, anglais))

    print("\nCascade : la TF-IDF decide si sa probabilite depasse le seuil (ou est sous 1 - seuil),")
    print("sinon le texte part au MiniLM.\n")
    print(f"{'seuil':>6} {'part MiniLM':>12} {'globale':>8} {'anglais':>8} {'hors angl.':>11} {'estim. test':>12}")
    confiance_tfidf = np.maximum(p_tfidf, 1 - p_tfidf)
    for seuil in SEUILS_CONFIANCE:
        vers_minilm = confiance_tfidf < seuil
        prediction = np.where(vers_minilm, p_minilm > 0.5, p_tfidf > 0.5)
        globale, acc_anglais, acc_autres, estimation = accuracies(prediction == y_val, anglais)
        print(
            f"{seuil:>6.2f} {vers_minilm.mean():>12.0%} {globale:>8.3f} {acc_anglais:>8.3f} "
            f"{acc_autres:>11.3f} {estimation:>12.3f}"
        )

    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    with (DOSSIER_RESULTATS / "probas_validation.csv").open("w", newline="", encoding="utf-8") as fichier:
        ecrivain = csv.writer(fichier)
        ecrivain.writerow(["label", "anglais", "proba_tfidf", "proba_minilm"])
        ecrivain.writerows(zip(y_val, anglais.astype(int), p_tfidf.round(4), p_minilm.round(4)))
    print(f"\nProbabilites enregistrees dans {DOSSIER_RESULTATS / 'probas_validation.csv'}")


if __name__ == "__main__":
    main()
