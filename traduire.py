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
import re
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
    # Langues ajoutees dans v2
    "chinois": "zho_Hans",
    "japonais": "jpn_Jpan",
    "coreen": "kor_Hang",
    "thai": "tha_Thai",
    "arabe": "arb_Arab",
    "hindi": "hin_Deva",
}
LANGUES_V1 = ["francais", "allemand", "espagnol", "italien", "neerlandais"]
# Rapport de longueur (traduction / source, en caracteres) juge plausible selon l'ecriture :
# le chinois et le japonais sont bien plus compacts que l'anglais
BORNES_LONGUEUR = {"chinois": (0.12, 1.0), "japonais": (0.15, 1.2), "coreen": (0.2, 1.3)}
BORNES_PAR_DEFAUT = (0.5, 2.0)


def lire_arguments():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--modele", default="facebook/nllb-200-distilled-600M")
    parseur.add_argument("--nombre", type=int, default=0, help="nombre de textes a traduire (0 = tous)")
    parseur.add_argument("--max-caracteres", type=int, default=1000)
    parseur.add_argument("--min-caracteres", type=int, default=0, help="ne traduit que les textes plus longs que ca")
    parseur.add_argument(
        "--par-phrases",
        action="store_true",
        help="decoupe chaque texte en phrases, traduit chaque phrase puis recolle (pour les longs prompts)",
    )
    parseur.add_argument("--taille-lot", type=int, default=64)
    parseur.add_argument("--graine", type=int, default=0)
    parseur.add_argument("--toutes-langues", action="store_true", help="chaque texte vers toutes les langues cibles")
    parseur.add_argument("--langues-par-texte", type=int, default=1, help="nombre de langues cibles tirees par texte")
    parseur.add_argument(
        "--langues",
        nargs="+",
        default=LANGUES_V1,
        choices=list(CODES_NLLB),
        help="langues cibles (par defaut les 5 de v1 ; pour v2 : toutes)",
    )
    parseur.add_argument(
        "--partie",
        choices=["entrainement", "validation"],
        default="entrainement",
        help="partie du decoupage 80/20 a traduire (validation : seulement pour le modele final sur 100 %%)",
    )
    parseur.add_argument("--sortie", default=str(FICHIER_SORTIE))
    return parseur.parse_args()


def textes_a_traduire(
    nombre,
    max_caracteres,
    graine,
    toutes_langues=False,
    partie="entrainement",
    langues=None,
    par_texte=1,
    min_caracteres=0,
):
    with FICHIER_TRAIN.open(newline="", encoding="utf-8") as fichier:
        lignes = list(csv.DictReader(fichier))
    labels = [int(ligne["label"]) for ligne in lignes]
    # Meme decoupage que partout ailleurs : on ne garde que la partie entrainement
    lignes_entr, lignes_val = train_test_split(lignes, test_size=0.2, stratify=labels, random_state=42)
    source = lignes_entr if partie == "entrainement" else lignes_val
    candidats = [
        ligne
        for ligne in source
        if min_caracteres < len(ligne["text"]) <= max_caracteres and est_anglais(ligne["text"])
    ]
    generateur = random.Random(graine)
    generateur.shuffle(candidats)
    if nombre:
        candidats = candidats[:nombre]
    langues = list(langues or LANGUES_V1)
    if toutes_langues:
        return [(ligne, langue) for ligne in candidats for langue in langues]
    par_texte = min(par_texte, len(langues))
    return [(ligne, langue) for ligne in candidats for langue in generateur.sample(langues, par_texte)]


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
        if not any(cible == langue for _, cible in taches):
            continue
        # Groupes par langue cible, tries par longueur : lots homogenes, peu de remplissage
        groupe = sorted((ligne for ligne, cible in taches if cible == langue), key=lambda ligne: len(ligne["text"]))
        for depart in range(0, len(groupe), taille_lot):
            lot = groupe[depart : depart + taille_lot]
            for ligne, traduction in zip(lot, traducteur.traduire([ligne["text"] for ligne in lot], code)):
                resultats.append((ligne, langue, traduction))
            fait = len(resultats)
            print(f"  {fait}/{len(taches)} traduits ({fait / (time.perf_counter() - debut):.1f} textes/s)", flush=True)
    return resultats


def traduction_plausible(source, traduction, langue="francais"):
    """NLLB traduit phrase par phrase : sur un texte de plusieurs phrases, il lui arrive
    de n'en traduire qu'une partie (ou de boucler). On ecarte les traductions dont la
    longueur s'eloigne trop de celle du texte source (bornes adaptees a l'ecriture)."""
    rapport = len(traduction) / max(1, len(source))
    minimum, maximum = BORNES_LONGUEUR.get(langue, BORNES_PAR_DEFAUT)
    boucle = re.search(r"(.{4,}?)\1{3,}", traduction) is not None  # NLLB qui repete la meme sequence
    return bool(traduction.strip()) and minimum <= rapport <= maximum and not boucle


# Fin de phrase suivie d'espaces, ou retour a la ligne : on garde le separateur pour recoller
DECOUPAGE = re.compile(r"(?<=[.!?])(\s+)|(\n+)")
LANGUES_SANS_ESPACES = {"chinois", "japonais", "thai"}


def decouper(texte, longueur_max=400):
    """Renvoie [(segment, separateur_apres), ...]. Les segments trop longs sont coupes aux virgules."""
    morceaux, debut = [], 0
    for separation in DECOUPAGE.finditer(texte):
        morceaux.append((texte[debut : separation.start()], separation.group(0)))
        debut = separation.end()
    morceaux.append((texte[debut:], ""))
    resultat = []
    for segment, separateur in morceaux:
        while len(segment) > longueur_max and "," in segment[:longueur_max]:
            coupure = segment[:longueur_max].rfind(",") + 1
            resultat.append((segment[:coupure], " "))
            segment = segment[coupure:].lstrip()
        resultat.append((segment, separateur))
    return [(segment, separateur) for segment, separateur in resultat if segment.strip()]


def traduire_par_phrases(taches, traducteur, taille_lot):
    """Traduit chaque phrase separement (NLLB est entraine sur des phrases), puis recolle les textes."""
    resultats = []
    debut = time.perf_counter()
    for langue, code in CODES_NLLB.items():
        groupe = [ligne for ligne, cible in taches if cible == langue]
        if not groupe:
            continue
        decoupes = [decouper(ligne["text"]) for ligne in groupe]
        phrases = [(i, j, segment) for i, morceaux in enumerate(decoupes) for j, (segment, _) in enumerate(morceaux)]
        phrases.sort(key=lambda element: len(element[2]))
        traductions = [[None] * len(morceaux) for morceaux in decoupes]
        for depart in range(0, len(phrases), taille_lot):
            lot = phrases[depart : depart + taille_lot]
            for (i, j, _), traduction in zip(lot, traducteur.traduire([segment for _, _, segment in lot], code)):
                traductions[i][j] = traduction
        for ligne, morceaux, traduits in zip(groupe, decoupes, traductions):
            texte = ""
            for (_, separateur), traduit in zip(morceaux, traduits):
                # Chinois, japonais, thai : pas d'espace entre les phrases (les retours a la ligne restent)
                if langue in LANGUES_SANS_ESPACES and "\n" not in separateur:
                    separateur = ""
                texte += traduit + separateur
            resultats.append((ligne, langue, texte.strip()))
        print(f"  {langue} : {len(groupe)} textes ({len(phrases)} phrases), {time.perf_counter() - debut:.0f} s", flush=True)
    return resultats


def ecrire(resultats, chemin=FICHIER_SORTIE, prefixe="tr"):
    ecartees = 0
    with Path(chemin).open("w", newline="", encoding="utf-8") as fichier:
        ecrivain = csv.writer(fichier)
        ecrivain.writerow(["id", "text", "label", "langue", "id_source"])
        for numero, (ligne, langue, traduction) in enumerate(resultats, start=1):
            if not traduction_plausible(ligne["text"], traduction, langue):
                ecartees += 1
                continue
            ecrivain.writerow([f"{prefixe}{numero}", traduction, ligne["label"], langue, ligne["id"]])
    print(f"{ecartees} traductions ecartees (longueur incoherente avec le texte source)")


def main():
    arguments = lire_arguments()
    taches = textes_a_traduire(
        arguments.nombre,
        arguments.max_caracteres,
        arguments.graine,
        arguments.toutes_langues,
        arguments.partie,
        arguments.langues,
        arguments.langues_par_texte,
        arguments.min_caracteres,
    )
    print(f"{len(taches)} traductions a faire (partie {arguments.partie})")
    traducteur = Traducteur(arguments.modele)
    print(f"Traducteur charge sur {traducteur.peripherique}")
    if arguments.par_phrases:
        resultats = traduire_par_phrases(taches, traducteur, arguments.taille_lot)
    else:
        resultats = traduire_tout(taches, traducteur, arguments.taille_lot)
    prefixe = "trv" if arguments.partie == "validation" else ("trl" if arguments.par_phrases else "tr")
    ecrire(resultats, arguments.sortie, prefixe)
    print(f"Ecrit : {arguments.sortie}")


if __name__ == "__main__":
    main()
