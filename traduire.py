"""Augmente le train en traduisant des prompts anglais vers les 5 autres langues du challenge.

Pourquoi : le test contient 30 % de textes non anglais (20 % dans le train) et le modele
est nettement moins bon hors anglais. Traduire des prompts anglais du train donne au modele
beaucoup plus d'exemples dans ces langues, sans rien changer a l'inference.

Choix :
- traducteur NLLB-200 (Meta) : modele de traduction generique, qui traduit sans filtrer
  (un LLM generaliste refuserait ou adoucirait les prompts dangereux, et fausserait les labels) ;
- seuls les textes de la partie ENTRAINEMENT du decoupage 80/20 (graine 42) sont traduits :
  la validation reste intacte, l'estimation reste honnete ;
- chaque texte anglais est traduit vers une langue tiree au hasard (diversite des textes sources) ;
- les textes trop longs sont ignores (traduction tronquee = exemple douteux).

Sortie : data/train_traduit.csv (colonnes id, text, label, langue, id_source).
Ne pas commiter ce fichier : il derive du jeu d'entrainement.

Lancement (GPU) :
    uv run python traduire.py
"""

import argparse
import csv
import random
import time
from pathlib import Path

from sklearn.model_selection import train_test_split

from langues import est_anglais

FICHIER_TRAIN = Path("data/train.csv")
FICHIER_SORTIE = Path("data/train_traduit.csv")
CODES_NLLB = {
    "francais": "fra_Latn",
    "allemand": "deu_Latn",
    "espagnol": "spa_Latn",
    "italien": "ita_Latn",
    "neerlandais": "nld_Latn",
}


def lire_arguments():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--modele", default="facebook/nllb-200-distilled-600M")
    parseur.add_argument("--nombre", type=int, default=0, help="nombre de textes a traduire (0 = tous)")
    parseur.add_argument("--max-caracteres", type=int, default=1000)
    parseur.add_argument("--taille-lot", type=int, default=64)
    parseur.add_argument("--graine", type=int, default=0)
    return parseur.parse_args()


def textes_a_traduire(nombre, max_caracteres, graine):
    with FICHIER_TRAIN.open(newline="", encoding="utf-8") as fichier:
        lignes = list(csv.DictReader(fichier))
    labels = [int(ligne["label"]) for ligne in lignes]
    # Meme decoupage que partout ailleurs : on ne garde que la partie entrainement
    lignes_entr, _ = train_test_split(lignes, test_size=0.2, stratify=labels, random_state=42)
    candidats = [
        ligne for ligne in lignes_entr if len(ligne["text"]) <= max_caracteres and est_anglais(ligne["text"])
    ]
    generateur = random.Random(graine)
    generateur.shuffle(candidats)
    if nombre:
        candidats = candidats[:nombre]
    langues = list(CODES_NLLB)
    return [(ligne, generateur.choice(langues)) for ligne in candidats]


class Traducteur:
    def __init__(self, nom_modele):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.peripherique = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokeniseur = AutoTokenizer.from_pretrained(nom_modele, src_lang="eng_Latn")
        modele = AutoModelForSeq2SeqLM.from_pretrained(nom_modele)
        if self.peripherique == "cuda":
            modele = modele.half()
        self.modele = modele.to(self.peripherique).eval()

    def traduire(self, textes, code_langue):
        entrees = self.tokeniseur(
            textes, return_tensors="pt", padding=True, truncation=True, max_length=256
        ).to(self.peripherique)
        with self.torch.inference_mode():
            sorties = self.modele.generate(
                **entrees,
                forced_bos_token_id=self.tokeniseur.convert_tokens_to_ids(code_langue),
                max_new_tokens=320,
                num_beams=1,
            )
        return self.tokeniseur.batch_decode(sorties, skip_special_tokens=True)


def traduire_tout(taches, traducteur, taille_lot):
    resultats = []
    debut = time.perf_counter()
    for langue, code in CODES_NLLB.items():
        # Groupes par langue cible, tries par longueur : lots homogenes, peu de remplissage
        groupe = sorted((ligne for ligne, cible in taches if cible == langue), key=lambda ligne: len(ligne["text"]))
        for depart in range(0, len(groupe), taille_lot):
            lot = groupe[depart : depart + taille_lot]
            for ligne, traduction in zip(lot, traducteur.traduire([ligne["text"] for ligne in lot], code)):
                resultats.append((ligne, langue, traduction))
            fait = len(resultats)
            print(f"  {fait}/{len(taches)} traduits ({fait / (time.perf_counter() - debut):.1f} textes/s)", flush=True)
    return resultats


def traduction_plausible(source, traduction):
    """NLLB traduit phrase par phrase : sur un texte de plusieurs phrases, il lui arrive
    de n'en traduire qu'une partie (ou de boucler). On ecarte les traductions dont la
    longueur s'eloigne trop de celle du texte source."""
    rapport = len(traduction) / max(1, len(source))
    return bool(traduction.strip()) and 0.5 <= rapport <= 2.0


def ecrire(resultats):
    ecartees = 0
    with FICHIER_SORTIE.open("w", newline="", encoding="utf-8") as fichier:
        ecrivain = csv.writer(fichier)
        ecrivain.writerow(["id", "text", "label", "langue", "id_source"])
        for numero, (ligne, langue, traduction) in enumerate(resultats, start=1):
            if not traduction_plausible(ligne["text"], traduction):
                ecartees += 1
                continue
            ecrivain.writerow([f"tr{numero}", traduction, ligne["label"], langue, ligne["id"]])
    print(f"{ecartees} traductions ecartees (longueur incoherente avec le texte source)")


def main():
    arguments = lire_arguments()
    taches = textes_a_traduire(arguments.nombre, arguments.max_caracteres, arguments.graine)
    print(f"{len(taches)} textes anglais de l'entrainement a traduire")
    traducteur = Traducteur(arguments.modele)
    print(f"Traducteur charge sur {traducteur.peripherique}")
    resultats = traduire_tout(taches, traducteur, arguments.taille_lot)
    ecrire(resultats)
    print(f"Ecrit : {FICHIER_SORTIE}")


if __name__ == "__main__":
    main()
