"""Accuracy par langue sur la validation (decoupage 80/20, graine 42) et estimation du test v2.

Le test v2 contient 40 % d'anglais et 60 % reparti a egalite entre les 11 autres langues :
l'estimation pondere donc chaque langue comme dans le test, pas comme dans la validation.

Lancement, depuis la racine du depot :
    uv run python evaluer_v2.py --modeles models/minilm_v2 models/eleve_v2_elague
Les BERT (MiniLM, eleve elague) passent par bert_minimal (comme a la soumission),
les autres (XLM-R) par transformers.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

import bert_minimal
from langues import LANGUES_V2, estimation_test_v2, langue_probable


def lire_validation():
    with open("data/train.csv", newline="", encoding="utf-8") as fichier:
        lignes = list(csv.DictReader(fichier))
    textes = [ligne["text"] for ligne in lignes]
    labels = [int(ligne["label"]) for ligne in lignes]
    _, textes_val, _, y_val = train_test_split(textes, labels, test_size=0.2, stratify=labels, random_state=42)
    return textes_val, np.array(y_val)


@torch.inference_mode()
def logits(dossier, textes, peripherique):
    config = json.loads((Path(dossier) / "config.json").read_text())
    if config.get("model_type") == "bert":
        modele, tokeniseur, correspondance = bert_minimal.charger(dossier, peripherique, peripherique == "cuda")
        return bert_minimal.predire_logits(modele, tokeniseur, correspondance, textes, peripherique)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokeniseur = AutoTokenizer.from_pretrained(dossier)
    modele = AutoModelForSequenceClassification.from_pretrained(dossier, use_kernels=False)
    modele = (modele.half() if peripherique == "cuda" else modele).to(peripherique).eval()
    ordre = sorted(range(len(textes)), key=lambda i: len(textes[i]))
    sortie = np.zeros((len(textes), 2), dtype=np.float32)
    for depart in range(0, len(ordre), 256):
        indices = ordre[depart : depart + 256]
        entrees = tokeniseur(
            [textes[i] for i in indices], truncation=True, max_length=128, padding=True, return_tensors="pt"
        ).to(peripherique)
        sortie[indices] = modele(**entrees).logits.float().cpu().numpy()
    return sortie


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--modeles", nargs="+", required=True)
    arguments = parseur.parse_args()
    peripherique = "cuda" if torch.cuda.is_available() else "cpu"

    textes_val, y_val = lire_validation()
    langues = [langue_probable(texte) for texte in textes_val]
    effectifs = {l: sum(x == l or (l == "anglais" and x == "inconnue") for x in langues) for l in LANGUES_V2}
    print(f"Validation : {len(textes_val)} textes ; effectifs : {effectifs}\n")

    colonnes = ["globale", "estim. v2"] + LANGUES_V2
    print(f"{'modele':<26}" + "".join(f"{c[:9]:>10}" for c in colonnes))
    tous = []
    for dossier in arguments.modeles:
        sortie = logits(dossier, textes_val, peripherique)
        tous.append(sortie)
        correct = sortie.argmax(1) == y_val
        estimation, par_langue = estimation_test_v2(correct, langues)
        valeurs = [correct.mean(), estimation] + [par_langue.get(l, (float("nan"), 0))[0] for l in LANGUES_V2]
        print(f"{Path(dossier).name[:25]:<26}" + "".join(f"{v:>10.3f}" for v in valeurs))
    if len(tous) > 1:
        correct = np.mean(tous, axis=0).argmax(1) == y_val
        estimation, par_langue = estimation_test_v2(correct, langues)
        valeurs = [correct.mean(), estimation] + [par_langue.get(l, (float("nan"), 0))[0] for l in LANGUES_V2]
        print(f"{'moyenne des modeles':<26}" + "".join(f"{v:>10.3f}" for v in valeurs))
    print("\nAttention : les langues a faible effectif ont une accuracy tres bruitee (+/- 5 a 10 points).")


if __name__ == "__main__":
    main()
