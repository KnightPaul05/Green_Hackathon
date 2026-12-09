"""Distillation : un ou plusieurs professeurs (gros, precis) enseignent a un eleve (petit, rapide).

Principe : l'eleve n'apprend pas seulement les labels 0/1, il apprend aussi les probabilites
des professeurs ("ce prompt est dangereux a 70 %"). Cette information plus riche lui permet
de recuperer une bonne partie de la precision des professeurs, pour le cout d'inference
d'un petit modele.

Perte = alpha * entropie croisee (labels)
      + (1 - alpha) * T^2 * KL(professeurs || eleve), a la temperature T.

Deux modes :
- par defaut : decoupage 80/20 (graine 42), l'eleve est evalue sur la validation par langue ;
- --tout-le-train : 100 % des donnees, pas de validation, on garde la derniere epoque (modele final).

Exemple :
    uv run python distiller.py --professeurs models/xlmr_large models/xlmr_traduit \\
        --donnees-supplementaires data/train_traduit.csv --sortie models/eleve_val
"""

import argparse
import csv
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from langues import PART_NON_ANGLAIS_TEST, est_anglais

FICHIER_TRAIN = Path("data/train.csv")


def lire_arguments():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--professeurs", nargs="+", required=True, help="dossiers des professeurs fine-tunes")
    parseur.add_argument("--eleve", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    parseur.add_argument("--sortie", required=True)
    parseur.add_argument("--donnees-supplementaires", nargs="*", default=[], help="un ou plusieurs CSV ajoutes a l'entrainement")
    parseur.add_argument("--tout-le-train", action="store_true")
    parseur.add_argument("--epoques", type=int, default=5)
    parseur.add_argument("--taux-apprentissage", type=float, default=5e-5)
    parseur.add_argument("--taille-lot", type=int, default=32)
    parseur.add_argument("--max-tokens", type=int, default=128)
    parseur.add_argument("--temperature", type=float, default=2.0)
    parseur.add_argument("--alpha", type=float, default=0.3, help="poids des labels (1 - alpha : professeurs)")
    parseur.add_argument("--sous-echantillon", type=int, default=0, help="pour tester vite (0 = tout)")
    return parseur.parse_args()


def lire_donnees(tout_le_train):
    with FICHIER_TRAIN.open(newline="", encoding="utf-8") as fichier:
        lignes = list(csv.DictReader(fichier))
    textes = [ligne["text"] for ligne in lignes]
    labels = [int(ligne["label"]) for ligne in lignes]
    if tout_le_train:
        return textes, [], labels, []
    return train_test_split(textes, labels, test_size=0.2, stratify=labels, random_state=42)


def lire_supplementaires(chemin, textes_val):
    with FICHIER_TRAIN.open(newline="", encoding="utf-8") as fichier:
        texte_par_id = {ligne["id"]: ligne["text"] for ligne in csv.DictReader(fichier)}
    validation = set(textes_val)
    with chemin.open(newline="", encoding="utf-8") as fichier:
        lignes = list(csv.DictReader(fichier))
    if any(texte_par_id.get(ligne["id_source"]) in validation for ligne in lignes):
        raise SystemExit("Des exemples supplementaires viennent de la validation : arret")
    return [ligne["text"] for ligne in lignes], [int(ligne["label"]) for ligne in lignes]


@torch.inference_mode()
def logits_modele(dossier, textes, peripherique, max_tokens, taille_lot=256):
    """Logits d'un modele fine-tune sur une liste de textes (GPU, demi-precision, lots tries)."""
    tokeniseur = AutoTokenizer.from_pretrained(dossier)
    modele = AutoModelForSequenceClassification.from_pretrained(dossier, use_kernels=False)
    if peripherique == "cuda":
        modele = modele.half()
    modele = modele.to(peripherique).eval()
    ordre = sorted(range(len(textes)), key=lambda i: len(textes[i]))
    sortie = np.zeros((len(textes), 2), dtype=np.float32)
    for depart in range(0, len(ordre), taille_lot):
        indices = ordre[depart : depart + taille_lot]
        entrees = tokeniseur(
            [textes[i] for i in indices], truncation=True, max_length=max_tokens, padding=True, return_tensors="pt"
        ).to(peripherique)
        sortie[indices] = modele(**entrees).logits.float().cpu().numpy()
    del modele
    if peripherique == "cuda":
        torch.cuda.empty_cache()
    return sortie


def logits_professeurs(dossiers, textes, peripherique, max_tokens):
    """Moyenne des logits des professeurs (ensemble)."""
    total = None
    for dossier in dossiers:
        debut = time.perf_counter()
        logits = logits_modele(dossier, textes, peripherique, max_tokens)
        print(f"  professeur {dossier} : {len(textes)} textes en {time.perf_counter() - debut:.0f} s", flush=True)
        total = logits if total is None else total + logits
    return total / len(dossiers)


def rapport(nom, probas, labels, textes):
    labels = np.asarray(labels)
    anglais = np.array([est_anglais(texte) for texte in textes])
    correct = (probas > 0.5) == labels
    acc_anglais, acc_autres = correct[anglais].mean(), correct[~anglais].mean()
    estimation = (1 - PART_NON_ANGLAIS_TEST) * acc_anglais + PART_NON_ANGLAIS_TEST * acc_autres
    print(f"{nom:<34} {correct.mean():>8.4f} {acc_anglais:>8.4f} {acc_autres:>11.4f} {estimation:>12.4f}", flush=True)
    return estimation


def main():
    arguments = lire_arguments()
    torch.manual_seed(0)
    peripherique = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Peripherique : {peripherique}", flush=True)

    textes_entr, textes_val, y_entr, y_val = lire_donnees(arguments.tout_le_train)
    if arguments.donnees_supplementaires:
        for chemin in arguments.donnees_supplementaires:
            textes_sup, y_sup = lire_supplementaires(Path(chemin), textes_val)
            textes_entr, y_entr = textes_entr + textes_sup, y_entr + y_sup
            print(f"{len(textes_sup)} exemples ajoutes depuis {chemin}", flush=True)
    if arguments.sous_echantillon:
        n = arguments.sous_echantillon
        textes_entr, y_entr, textes_val, y_val = textes_entr[:n], y_entr[:n], textes_val[: n // 4], y_val[: n // 4]
    print(f"{len(textes_entr)} textes d'entrainement, {len(textes_val)} de validation", flush=True)

    print("Calcul des probabilites des professeurs...", flush=True)
    cibles_entr = logits_professeurs(arguments.professeurs, textes_entr, peripherique, arguments.max_tokens)
    accord = ((cibles_entr.argmax(1)) == np.asarray(y_entr)).mean()
    print(f"Accord professeurs / labels sur l'entrainement : {accord:.4f}", flush=True)

    if textes_val:
        print(f"\n{'modele':<34} {'globale':>8} {'anglais':>8} {'hors angl.':>11} {'estim. test':>12}")
        for dossier in arguments.professeurs:
            logits = logits_modele(dossier, textes_val, peripherique, arguments.max_tokens)
            rapport(f"professeur {Path(dossier).name}", torch.tensor(logits).softmax(-1)[:, 1].numpy(), y_val, textes_val)
        logits_ens = logits_professeurs(arguments.professeurs, textes_val, peripherique, arguments.max_tokens)
        rapport("ensemble des professeurs", torch.tensor(logits_ens).softmax(-1)[:, 1].numpy(), y_val, textes_val)
        print()

    tokeniseur = AutoTokenizer.from_pretrained(arguments.eleve)
    eleve = AutoModelForSequenceClassification.from_pretrained(arguments.eleve, num_labels=2, use_kernels=False)
    eleve = eleve.to(peripherique)

    encodages = tokeniseur(textes_entr, truncation=True, max_length=arguments.max_tokens)
    exemples = [
        {"input_ids": ids, "attention_mask": masque, "labels": label, "cible": i}
        for i, (ids, masque, label) in enumerate(zip(encodages["input_ids"], encodages["attention_mask"], y_entr))
    ]
    assembleur = DataCollatorWithPadding(tokeniseur)

    def assembler(lot):
        # Copies : les exemples sont reutilises a chaque epoque, il ne faut pas les modifier
        indices = torch.tensor([exemple["cible"] for exemple in lot])
        sortie = assembleur([{cle: v for cle, v in exemple.items() if cle != "cible"} for exemple in lot])
        sortie["cible"] = indices
        return sortie

    lots = DataLoader(exemples, batch_size=arguments.taille_lot, shuffle=True, collate_fn=assembler)
    cibles = torch.tensor(cibles_entr)
    optimiseur = torch.optim.AdamW(eleve.parameters(), lr=arguments.taux_apprentissage, weight_decay=0.01)
    nb_pas = len(lots) * arguments.epoques
    planificateur = get_linear_schedule_with_warmup(optimiseur, int(0.06 * nb_pas), nb_pas)
    precision_mixte = peripherique == "cuda"
    echelle = torch.amp.GradScaler(enabled=precision_mixte)
    temperature, alpha = arguments.temperature, arguments.alpha

    dossier_sortie = Path(arguments.sortie)
    meilleure = -1.0
    for epoque in range(1, arguments.epoques + 1):
        eleve.train()
        debut = time.perf_counter()
        for lot in lots:
            logits_prof = cibles[lot.pop("cible")].to(peripherique)
            lot = {cle: valeur.to(peripherique) for cle, valeur in lot.items()}
            with torch.autocast(device_type=peripherique, dtype=torch.float16, enabled=precision_mixte):
                logits = eleve(input_ids=lot["input_ids"], attention_mask=lot["attention_mask"]).logits
            logits = logits.float()
            perte_labels = F.cross_entropy(logits, lot["labels"])
            perte_prof = F.kl_div(
                F.log_softmax(logits / temperature, -1),
                F.softmax(logits_prof / temperature, -1),
                reduction="batchmean",
            ) * temperature**2
            perte = alpha * perte_labels + (1 - alpha) * perte_prof
            optimiseur.zero_grad()
            echelle.scale(perte).backward()
            echelle.unscale_(optimiseur)
            torch.nn.utils.clip_grad_norm_(eleve.parameters(), 1.0)
            echelle.step(optimiseur)
            echelle.update()
            planificateur.step()

        duree = time.perf_counter() - debut
        if not textes_val:
            print(f"Epoque {epoque} terminee ({duree:.0f} s)", flush=True)
            continue
        eleve.eval()
        eleve.save_pretrained(dossier_sortie / "_courant")
        tokeniseur.save_pretrained(dossier_sortie / "_courant")
        logits = logits_modele(dossier_sortie / "_courant", textes_val, peripherique, arguments.max_tokens)
        estimation = rapport(f"eleve epoque {epoque} ({duree:.0f} s)", torch.tensor(logits).softmax(-1)[:, 1].numpy(), y_val, textes_val)
        if estimation > meilleure:
            meilleure = estimation
            eleve.save_pretrained(dossier_sortie)
            tokeniseur.save_pretrained(dossier_sortie)

    if not textes_val:
        eleve.save_pretrained(dossier_sortie)
        tokeniseur.save_pretrained(dossier_sortie)
    shutil.rmtree(dossier_sortie / "_courant", ignore_errors=True)
    print(f"\nEleve enregistre dans {dossier_sortie}", flush=True)
    if textes_val:
        print(f"Meilleure estimation pour le test (validation ponderee 70/30) : {meilleure:.4f}")
        print("Reperes : MiniLM traduit 0,896 ; XLM-R traduit 0,908 en globale")


if __name__ == "__main__":
    main()
