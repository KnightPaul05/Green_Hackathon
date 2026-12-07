"""Script d'inference soumis : TF-IDF mots + caracteres et regression logistique.

L'evaluation fournit GREENAIHACK_TEST_DATA (CSV avec les colonnes id et text).
Le script ecrit predictions.json, une prediction par ligne dans l'ordre du CSV :
0 pour un prompt safe, 1 pour un prompt unsafe.

Tout ce qui est ici est mesure (imports, chargement, prediction) : rester minimal.
"""

import csv
import json
import os
import sys
from pathlib import Path

import joblib

ECHANTILLON = Path("data/sample.csv")
FICHIER_MODELE = Path("models/tfidf_mots_caracteres/modele.joblib")


def main():
    chemin = Path(os.environ.get("GREENAIHACK_TEST_DATA") or ECHANTILLON)
    if not chemin.is_file():
        sys.exit(f"{chemin} introuvable : definir GREENAIHACK_TEST_DATA vers un fichier CSV")
    with chemin.open(newline="", encoding="utf-8") as fichier:
        textes = [ligne["text"] for ligne in csv.DictReader(fichier)]

    modele = joblib.load(FICHIER_MODELE)
    # Prediction en un seul lot : bien plus rapide qu'un appel par texte
    predictions = [int(p) for p in modele.predict(textes)]

    Path("predictions.json").write_text(json.dumps({"predictions": predictions}))


if __name__ == "__main__":
    main()
