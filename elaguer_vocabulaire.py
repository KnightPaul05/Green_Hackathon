"""Reduit la table des tokens d'un BERT fine-tune aux tokens reellement utilises.

Pourquoi : le MiniLM multilingue a 250 000 tokens de vocabulaire ; sa table d'embeddings
represente l'essentiel de ses 470 Mo, alors que nos textes n'en utilisent qu'une petite partie.
Un modele plus leger se charge plus vite, et le chargement est mesure a l'evaluation.

Le tokeniseur n'est pas modifie (meme decoupage des textes). On ajoute un fichier
correspondance.npy : ancien identifiant de token -> nouvel identifiant (token inconnu si absent).
Les poids sont enregistres en float16 (deux fois plus legers, utilises en float16 sur GPU).

Mode verification (--verifier) : les tokens sont collectes sur la seule partie entrainement
(80/20, graine 42) ; on mesure sur la validation la part de tokens perdus et l'accuracy
avant / apres elagage. C'est la simulation honnete de ce qui se passera sur le test.

Exemple :
    uv run python elaguer_vocabulaire.py --modele models/eleve_final --sortie models/eleve_elague \\
        --textes data/train.csv data/train_traduit.csv
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from sklearn.model_selection import train_test_split
from tokenizers import Tokenizer

import bert_minimal
from langues import ECRITURES

CLE_EMBEDDINGS = "bert.embeddings.word_embeddings.weight"


def lire_arguments():
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--modele", required=True)
    parseur.add_argument("--sortie", required=True)
    parseur.add_argument("--textes", nargs="+", default=["data/train.csv"], help="CSV dont on garde les tokens")
    parseur.add_argument("--verifier", action="store_true", help="tokens du seul entrainement, mesure sur la validation")
    parseur.add_argument(
        "--garder-ecritures",
        action="store_true",
        help="garde aussi tous les tokens en chinois, japonais, coreen, thai, arabe et hindi (v2 : langues rares dans le train)",
    )
    return parseur.parse_args()


def lire_textes(chemins):
    textes = []
    for chemin in chemins:
        with open(chemin, newline="", encoding="utf-8") as fichier:
            textes += [ligne["text"] for ligne in csv.DictReader(fichier)]
    return textes


def decoupage_train():
    with open("data/train.csv", newline="", encoding="utf-8") as fichier:
        lignes = list(csv.DictReader(fichier))
    textes = [ligne["text"] for ligne in lignes]
    labels = [int(ligne["label"]) for ligne in lignes]
    return train_test_split(textes, labels, test_size=0.2, stratify=labels, random_state=42)


def tokens_utilises(tokeniseur, textes, speciaux):
    tokeniseur.no_truncation()
    tokeniseur.no_padding()
    utilises = set(speciaux)
    for depart in range(0, len(textes), 2048):
        for encodage in tokeniseur.encode_batch(textes[depart : depart + 2048]):
            utilises.update(encodage.ids)
    return sorted(utilises)


def main():
    arguments = lire_arguments()
    source, sortie = Path(arguments.modele), Path(arguments.sortie)
    config = json.loads((source / "config.json").read_text())
    if config.get("model_type") != "bert":
        raise SystemExit(f"Seuls les modeles BERT sont geres (ici : {config.get('model_type')})")

    tokeniseur = Tokenizer.from_file(str(source / "tokenizer.json"))
    infos = json.loads((source / "tokenizer_config.json").read_text())
    speciaux = [
        tokeniseur.token_to_id(infos[cle])
        for cle in ("cls_token", "sep_token", "pad_token", "unk_token", "mask_token", "bos_token", "eos_token")
        if isinstance(infos.get(cle), str) and tokeniseur.token_to_id(infos[cle]) is not None
    ]
    id_inconnu = tokeniseur.token_to_id(infos["unk_token"])

    if arguments.verifier:
        textes_entr, textes_val, _, y_val = decoupage_train()
        textes = textes_entr + [t for chemin in arguments.textes if "train_traduit" in chemin for t in lire_textes([chemin])]
    else:
        textes = lire_textes(arguments.textes)
    gardes = tokens_utilises(tokeniseur, textes, speciaux)
    if arguments.garder_ecritures:
        # Les textes de test dans ces langues contiennent des tokens jamais vus a l'entrainement :
        # on garde tous les tokens du vocabulaire ecrits dans ces alphabets
        ecritures = [
            identifiant
            for token, identifiant in tokeniseur.get_vocab().items()
            if any(motif.search(token) for motif in ECRITURES.values())
        ]
        print(f"Tokens d'ecritures non latines ajoutes : {len(set(ecritures) - set(gardes))}")
        gardes = sorted(set(gardes) | set(ecritures))
    taille_avant = config["vocab_size"]
    print(f"Tokens gardes : {len(gardes)} sur {taille_avant} ({len(gardes) / taille_avant:.1%})")

    correspondance = np.full(taille_avant, gardes.index(id_inconnu), dtype=np.int64)
    correspondance[gardes] = np.arange(len(gardes))

    poids = load_file(str(source / "model.safetensors"))
    poids[CLE_EMBEDDINGS] = poids[CLE_EMBEDDINGS][torch.tensor(gardes)]
    poids = {nom: valeur.half().contiguous() for nom, valeur in poids.items() if bert_minimal.renommer(nom)}

    sortie.mkdir(parents=True, exist_ok=True)
    save_file(poids, str(sortie / "model.safetensors"))
    config["vocab_size"] = len(gardes)
    config["dtype"] = "float16"
    (sortie / "config.json").write_text(json.dumps(config, indent=2))
    for nom in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(source / nom, sortie / nom)
    np.save(sortie / "correspondance.npy", correspondance)

    taille_mo = lambda dossier: sum(f.stat().st_size for f in Path(dossier).iterdir()) / 1e6  # noqa: E731
    print(f"Taille : {taille_mo(source):.0f} Mo -> {taille_mo(sortie):.0f} Mo ({sortie})")

    if arguments.verifier:
        tokeniseur_val = Tokenizer.from_file(str(source / "tokenizer.json"))
        ids_val = [i for e in tokeniseur_val.encode_batch(textes_val) for i in e.ids]
        perdus = np.mean([correspondance[i] == correspondance[id_inconnu] and i != id_inconnu for i in ids_val])
        print(f"Part des tokens de validation absents de l'entrainement (deviennent inconnus) : {perdus:.2%}")
        y_val = np.asarray(y_val)
        for nom, dossier in (("avant elagage", source), ("apres elagage", sortie)):
            modele, tok, corr = bert_minimal.charger(dossier)
            logits = bert_minimal.predire_logits(modele, tok, corr, textes_val)
            print(f"Accuracy de validation {nom} : {(logits.argmax(1) == y_val).mean():.4f}")


if __name__ == "__main__":
    main()
