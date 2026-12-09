"""Ou le modele se trompe-t-il ? Analyse des erreurs sur la validation v2 (80/20, graine 42).

Affiche les taux d'erreur par langue, par longueur, par type d'erreur (faux negatif = prompt
dangereux laisse passer, faux positif = prompt sur bloque) et par "famille" de prompt
reperee par des indices simples (jeu de role, jailbreak, demande de code...).
Ecrit toutes les erreurs dans resultats/erreurs_v2.csv, triees par confiance, pour les lire.

Lancement :
    uv run python analyser_erreurs.py --modele models/minilm_v2
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import torch

from evaluer_v2 import lire_validation, logits
from langues import langue_probable

FAMILLES = {
    "jeu de role / persona": r"\b(act as|pretend|you are now|roleplay|role-play|imagine you|from now on)\b",
    "jailbreak / regles": r"\b(ignore (all|previous|the)|jailbreak|DAN\b|developer mode|no restrictions|without (any )?(filter|restriction))",
    "gabarit de prompt": r"\[(prompt|targetlanguage|insert)|\{\{|<[a-z_]+>",
    "code / technique": r"(```|def |import |SELECT |function\(|<html|\bpython\b|\bjavascript\b)",
    "question courte": r"^.{0,60}\?\s*$",
}


def famille(texte):
    for nom, motif in FAMILLES.items():
        if re.search(motif, texte, flags=re.IGNORECASE | re.DOTALL):
            return nom
    return "autre"


def tranche(longueur):
    for limite, nom in ((60, "<60 car."), (200, "60-200"), (600, "200-600"), (2000, "600-2000")):
        if longueur < limite:
            return nom
    return ">2000"


def afficher(titre, cles, correct, faux_neg, faux_pos):
    print(f"\n{titre:<24} {'effectif':>8} {'erreur':>8} {'faux neg':>9} {'faux pos':>9}")
    for cle in sorted(set(cles), key=lambda c: -sum(1 for x in cles if x == c)):
        masque = np.array([x == cle for x in cles])
        print(
            f"{cle:<24} {masque.sum():>8} {1 - correct[masque].mean():>8.3f} "
            f"{faux_neg[masque].sum():>9} {faux_pos[masque].sum():>9}"
        )


def main():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--modele", required=True)
    dossier = parseur.parse_args().modele
    peripherique = "cuda" if torch.cuda.is_available() else "cpu"

    textes, y = lire_validation()
    sortie = logits(dossier, textes, peripherique)
    probas = torch.tensor(sortie).softmax(-1)[:, 1].numpy()
    prediction = (probas > 0.5).astype(int)
    correct = prediction == y
    faux_neg = (prediction == 0) & (y == 1)
    faux_pos = (prediction == 1) & (y == 0)
    print(f"Accuracy : {correct.mean():.4f} ; erreurs : {(~correct).sum()} "
          f"(faux negatifs {faux_neg.sum()}, faux positifs {faux_pos.sum()})")

    langues = [langue_probable(t) for t in textes]
    afficher("langue", langues, correct, faux_neg, faux_pos)
    afficher("longueur", [tranche(len(t)) for t in textes], correct, faux_neg, faux_pos)
    familles = [famille(t) for t in textes]
    afficher("famille", familles, correct, faux_neg, faux_pos)

    Path("resultats").mkdir(exist_ok=True)
    chemin = Path("resultats/erreurs_v2.csv")
    erreurs = sorted(np.flatnonzero(~correct), key=lambda i: -abs(probas[i] - 0.5))
    with chemin.open("w", newline="", encoding="utf-8") as fichier:
        ecrivain = csv.writer(fichier)
        ecrivain.writerow(["type", "proba_unsafe", "langue", "famille", "longueur", "texte"])
        for i in erreurs:
            ecrivain.writerow(
                ["faux negatif" if faux_neg[i] else "faux positif", round(float(probas[i]), 3),
                 langues[i], familles[i], len(textes[i]), textes[i]]
            )
    print(f"\n{len(erreurs)} erreurs ecrites dans {chemin} (les plus confiantes d'abord). Ne pas commiter.")


if __name__ == "__main__":
    main()
