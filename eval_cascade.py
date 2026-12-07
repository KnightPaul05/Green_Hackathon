"""Script d'inference soumis : cascade TF-IDF puis MiniLM.

1. La TF-IDF (rapide) predit tous les textes.
2. Les textes ou elle hesite (probabilite entre 1 - SEUIL et SEUIL) sont repris par
   le MiniLM fine-tune (lent mais bien meilleur, surtout hors anglais).

Avec SEUIL = 0.70, environ 23 % des textes passent par le MiniLM en validation,
pour 88,6 % d'accuracy (TF-IDF seule : 84,3 %, MiniLM seul : 89,8 %).

L'evaluation fournit GREENAIHACK_TEST_DATA (CSV avec les colonnes id et text) ;
le script ecrit predictions.json, une prediction par ligne dans l'ordre du CSV.
Tout est mesure (imports, chargement, prediction) : rester minimal.
"""

import time

DEBUT_SCRIPT = time.perf_counter()

import csv  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import joblib  # noqa: E402

ECHANTILLON = Path("data/sample.csv")
FICHIER_TFIDF = Path("models/tfidf_mots_caracteres/modele.joblib")
DOSSIER_MINILM = Path("models/minilm_finetune")
SEUIL = 0.70
MAX_TOKENS = 128
TAILLE_LOT = 64


def chrono(etape):
    """Affiche le temps ecoule depuis le lancement (sur stderr, visible dans les logs).
    N'affiche que des durees et des comptes, jamais de texte ni de prediction."""
    print(f"[chrono] {time.perf_counter() - DEBUT_SCRIPT:7.2f} s  {etape}", file=sys.stderr)


def lire_textes():
    chemin = Path(os.environ.get("GREENAIHACK_TEST_DATA") or ECHANTILLON)
    if not chemin.is_file():
        sys.exit(f"{chemin} introuvable : definir GREENAIHACK_TEST_DATA vers un fichier CSV")
    with chemin.open(newline="", encoding="utf-8") as fichier:
        return [ligne["text"] for ligne in csv.DictReader(fichier)]


def predire_minilm(textes):
    # Imports lourds faits ici seulement : ils ne sont payes que s'il y a des cas incertains
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    chrono(f"imports torch + transformers (threads torch : {torch.get_num_threads()})")
    tokeniseur = AutoTokenizer.from_pretrained(DOSSIER_MINILM)
    # use_kernels=False : pas de telechargement depuis le Hub (pas d'internet a l'evaluation)
    modele = AutoModelForSequenceClassification.from_pretrained(DOSSIER_MINILM, use_kernels=False).eval()
    chrono("chargement du MiniLM")

    # Tri par longueur : les lots contiennent des textes de taille proche, donc peu de remplissage
    ordre = sorted(range(len(textes)), key=lambda i: len(textes[i]))
    predictions = [0] * len(textes)
    with torch.inference_mode():
        for depart in range(0, len(ordre), TAILLE_LOT):
            indices = ordre[depart : depart + TAILLE_LOT]
            entrees = tokeniseur(
                [textes[i] for i in indices],
                truncation=True,
                max_length=MAX_TOKENS,
                padding=True,
                return_tensors="pt",
            )
            for i, prediction in zip(indices, modele(**entrees).logits.argmax(-1).tolist()):
                predictions[i] = prediction
    chrono("prediction du MiniLM")
    return predictions


def main():
    chrono("imports de base")
    textes = lire_textes()
    chrono(f"lecture de {len(textes)} textes")

    modele_tfidf = joblib.load(FICHIER_TFIDF)
    chrono("chargement de la TF-IDF")
    probas = modele_tfidf.predict_proba(textes)[:, 1]
    predictions = [int(p > 0.5) for p in probas]
    chrono("prediction de la TF-IDF")

    incertains = [i for i, p in enumerate(probas) if 1 - SEUIL < p < SEUIL]
    chrono(f"{len(incertains)} textes incertains envoyes au MiniLM")
    if incertains:
        for i, prediction in zip(incertains, predire_minilm([textes[i] for i in incertains])):
            predictions[i] = prediction

    Path("predictions.json").write_text(json.dumps({"predictions": predictions}))
    chrono("fin")


if __name__ == "__main__":
    main()
