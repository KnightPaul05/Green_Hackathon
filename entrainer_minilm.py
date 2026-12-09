"""Fine-tune un petit transformer multilingue (MiniLM) directement sur les labels.

Lancement, depuis la racine du depot (GPU fortement conseille) :
    uv run python entrainer_minilm.py
Test rapide sur 2 000 textes, pour verifier que tout tourne :
    uv run python entrainer_minilm.py --sous-echantillon 2000 --epoques 1

Le script :
1. reprend le meme decoupage train / validation que les notebooks (80/20, graine 42) ;
2. fine-tune le modele et garde la meilleure epoque (accuracy de validation) dans models/ ;
3. mesure le temps d'inference sur CPU et l'extrapole au test (11 500 textes).

L'entrainement n'est pas score : ce script n'est pas soumis.
"""

import argparse
import csv
import time
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

FICHIER_TRAIN = Path("data/train.csv")
TAILLE_TEST = 11_500


def lire_arguments():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--modele", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    parseur.add_argument("--sortie", default="models/minilm_finetune")
    parseur.add_argument("--epoques", type=int, default=3)
    parseur.add_argument("--taux-apprentissage", type=float, default=5e-5)
    parseur.add_argument("--taille-lot", type=int, default=32)
    parseur.add_argument("--max-tokens", type=int, default=128)
    parseur.add_argument("--sous-echantillon", type=int, default=0, help="0 = tout le train")
    parseur.add_argument(
        "--tout-le-train",
        action="store_true",
        help="entraine sur 100 %% des donnees (pas de validation), garde la derniere epoque",
    )
    parseur.add_argument("--mesurer-cpu", action="store_true", help="mesure aussi le temps d'inference sur CPU")
    parseur.add_argument(
        "--donnees-supplementaires",
        nargs="*",
        default=[],
        help="un ou plusieurs CSV d'exemples ajoutes a l'entrainement uniquement (ex. data/train_traduit.csv)",
    )
    return parseur.parse_args()


def lire_donnees(sous_echantillon, tout_le_train=False):
    with FICHIER_TRAIN.open(newline="", encoding="utf-8") as fichier:
        lignes = list(csv.DictReader(fichier))
    textes = [ligne["text"] for ligne in lignes]
    labels = [int(ligne["label"]) for ligne in lignes]
    if tout_le_train:
        return textes, [], labels, []
    # Meme decoupage que les notebooks : resultats comparables
    textes_entr, textes_val, y_entr, y_val = train_test_split(
        textes, labels, test_size=0.2, stratify=labels, random_state=42
    )
    if sous_echantillon:
        textes_entr, y_entr = textes_entr[:sous_echantillon], y_entr[:sous_echantillon]
        textes_val, y_val = textes_val[: sous_echantillon // 4], y_val[: sous_echantillon // 4]
    return textes_entr, textes_val, y_entr, y_val


def lire_supplementaires(chemin, textes_val):
    """Exemples ajoutes a l'entrainement seulement. Securite : on refuse tout exemple
    dont le texte source serait dans la validation (sinon l'estimation serait faussee)."""
    with FICHIER_TRAIN.open(newline="", encoding="utf-8") as fichier:
        texte_par_id = {ligne["id"]: ligne["text"] for ligne in csv.DictReader(fichier)}
    validation = set(textes_val)
    with chemin.open(newline="", encoding="utf-8") as fichier:
        lignes = list(csv.DictReader(fichier))
    fuites = [ligne for ligne in lignes if texte_par_id.get(ligne["id_source"]) in validation]
    if fuites:
        raise SystemExit(f"{len(fuites)} exemples supplementaires viennent de la validation : arret")
    return [ligne["text"] for ligne in lignes], [int(ligne["label"]) for ligne in lignes]


def preparer_lots(tokeniseur, textes, labels, taille_lot, melanger, max_tokens):
    encodages = tokeniseur(textes, truncation=True, max_length=max_tokens)
    exemples = [
        {"input_ids": ids, "attention_mask": masque, "labels": label}
        for ids, masque, label in zip(encodages["input_ids"], encodages["attention_mask"], labels)
    ]
    assembleur = DataCollatorWithPadding(tokeniseur)
    return DataLoader(exemples, batch_size=taille_lot, shuffle=melanger, collate_fn=assembleur)


@torch.inference_mode()
def evaluer(modele, lots, peripherique):
    modele.eval()
    bons, total = 0, 0
    for lot in lots:
        lot = {cle: valeur.to(peripherique) for cle, valeur in lot.items()}
        predictions = modele(input_ids=lot["input_ids"], attention_mask=lot["attention_mask"]).logits.argmax(-1)
        bons += (predictions == lot["labels"]).sum().item()
        total += len(predictions)
    return bons / total


@torch.inference_mode()
def mesurer_inference_cpu(dossier_modele, textes, max_tokens, taille_lot=64):
    """Reproduit une inference realiste : CPU, textes tries par longueur pour limiter le remplissage."""
    debut = time.perf_counter()
    tokeniseur = AutoTokenizer.from_pretrained(dossier_modele)
    modele = AutoModelForSequenceClassification.from_pretrained(dossier_modele, use_kernels=False).eval()
    duree_chargement = time.perf_counter() - debut

    ordre = sorted(range(len(textes)), key=lambda i: len(textes[i]))
    debut = time.perf_counter()
    for depart in range(0, len(ordre), taille_lot):
        lot_textes = [textes[i] for i in ordre[depart : depart + taille_lot]]
        entrees = tokeniseur(lot_textes, truncation=True, max_length=max_tokens, padding=True, return_tensors="pt")
        modele(**entrees).logits.argmax(-1)
    duree_prediction = time.perf_counter() - debut
    return duree_chargement, duree_prediction


def main():
    arguments = lire_arguments()
    peripherique = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Peripherique : {peripherique}" + (f" ({torch.cuda.get_device_name(0)})" if peripherique == "cuda" else ""))
    if peripherique == "cpu":
        print("Attention : pas de GPU vu par PyTorch, l'entrainement sera tres lent.")

    textes_entr, textes_val, y_entr, y_val = lire_donnees(arguments.sous_echantillon, arguments.tout_le_train)
    if arguments.donnees_supplementaires:
        for chemin in arguments.donnees_supplementaires:
            textes_sup, y_sup = lire_supplementaires(Path(chemin), textes_val)
            textes_entr, y_entr = textes_entr + textes_sup, y_entr + y_sup
            print(f"{len(textes_sup)} exemples ajoutes depuis {chemin}", flush=True)
    print(f"{len(textes_entr)} textes d'entrainement, {len(textes_val)} de validation")

    tokeniseur = AutoTokenizer.from_pretrained(arguments.modele)
    # use_kernels=False : sinon transformers telecharge des noyaux optimises depuis le Hub
    # au passage en mode train/eval, ce qui echoue hors ligne (et a l'evaluation)
    modele = AutoModelForSequenceClassification.from_pretrained(
        arguments.modele, num_labels=2, use_kernels=False
    ).to(peripherique)

    lots_entr = preparer_lots(tokeniseur, textes_entr, y_entr, arguments.taille_lot, True, arguments.max_tokens)
    lots_val = None if arguments.tout_le_train else preparer_lots(
        tokeniseur, textes_val, y_val, 128, False, arguments.max_tokens
    )

    optimiseur = torch.optim.AdamW(modele.parameters(), lr=arguments.taux_apprentissage, weight_decay=0.01)
    nb_pas = len(lots_entr) * arguments.epoques
    planificateur = get_linear_schedule_with_warmup(optimiseur, int(0.06 * nb_pas), nb_pas)
    precision_mixte = peripherique == "cuda"
    echelle = torch.amp.GradScaler(enabled=precision_mixte)

    dossier_sortie = Path(arguments.sortie)
    meilleure_accuracy = 0.0
    for epoque in range(1, arguments.epoques + 1):
        modele.train()
        debut = time.perf_counter()
        for pas, lot in enumerate(lots_entr, start=1):
            lot = {cle: valeur.to(peripherique) for cle, valeur in lot.items()}
            with torch.autocast(device_type=peripherique, dtype=torch.float16, enabled=precision_mixte):
                perte = modele(**lot).loss
            optimiseur.zero_grad()
            echelle.scale(perte).backward()
            echelle.unscale_(optimiseur)
            torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            echelle.step(optimiseur)
            echelle.update()
            planificateur.step()
            if pas % 100 == 0:
                print(f"  epoque {epoque}, pas {pas}/{len(lots_entr)}, perte {perte.item():.4f}")

        if arguments.tout_le_train:
            print(f"Epoque {epoque} terminee ({time.perf_counter() - debut:.0f} s)")
            continue
        accuracy = evaluer(modele, lots_val, peripherique)
        print(f"Epoque {epoque} : accuracy validation {accuracy:.4f} ({time.perf_counter() - debut:.0f} s)")
        if accuracy > meilleure_accuracy:
            meilleure_accuracy = accuracy
            modele.save_pretrained(dossier_sortie)
            tokeniseur.save_pretrained(dossier_sortie)
            print(f"  meilleur modele enregistre dans {dossier_sortie}")

    if arguments.tout_le_train:
        modele.save_pretrained(dossier_sortie)
        tokeniseur.save_pretrained(dossier_sortie)
        print(f"Modele entraine sur 100 % des donnees enregistre dans {dossier_sortie}")
        return

    print(f"\nMeilleure accuracy de validation : {meilleure_accuracy:.4f}")
    print("Reperes validation : TF-IDF 0,843 ; MiniLM 0,898 (0,838 sur le test reel)")
    if not arguments.mesurer_cpu:
        return

    duree_chargement, duree_prediction = mesurer_inference_cpu(dossier_sortie, textes_val, arguments.max_tokens)
    duree_test = duree_chargement + duree_prediction * TAILLE_TEST / len(textes_val)
    print(f"Inference CPU : chargement {duree_chargement:.1f} s, prediction {duree_prediction:.1f} s pour {len(textes_val)} textes")
    print(f"Duree estimee sur le test (ce PC, sans l'import de torch) : {duree_test:.0f} s")
    print("Pour comparaison : TF-IDF = 9,7 s sur la machine d'evaluation.")


if __name__ == "__main__":
    main()
