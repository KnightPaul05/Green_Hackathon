"""Script d'inference soumis : MiniLM fine-tune sur tous les textes, sur le GPU L4.

Le diagnostic a montre que la machine d'evaluation expose un GPU L4 a PyTorch.
Sur GPU, le MiniLM traite tout le test en quelques secondes : plus besoin de la TF-IDF
(son chargement et sa prediction coutaient deja ~6,5 s).

Optimisations :
- demi-precision (float16) : deux fois moins de calcul et de memoire, perte d'accuracy negligeable ;
- tri des textes par longueur : chaque lot contient des textes de taille proche, peu de remplissage ;
- gros lots : le GPU est efficace quand il traite beaucoup de textes a la fois.
Repli automatique sur CPU si aucun GPU n'est visible (tests en local).

L'evaluation fournit GREENAIHACK_TEST_DATA (CSV avec les colonnes id et text) ;
le script ecrit predictions.json, une prediction par ligne dans l'ordre du CSV.
"""

import time

DEBUT_SCRIPT = time.perf_counter()

import csv  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

ECHANTILLON = Path("data/sample.csv")
DOSSIER_MINILM = Path("models/minilm_finetune")
MAX_TOKENS = 128
TAILLE_LOT_GPU = 512
TAILLE_LOT_CPU = 64


def chrono(etape):
    """Duree depuis le lancement, sur stderr (visible dans les logs). Jamais de texte ni de prediction."""
    print(f"[chrono] {time.perf_counter() - DEBUT_SCRIPT:7.2f} s  {etape}", file=sys.stderr)


def lire_textes():
    chemin = Path(os.environ.get("GREENAIHACK_TEST_DATA") or ECHANTILLON)
    if not chemin.is_file():
        sys.exit(f"{chemin} introuvable : definir GREENAIHACK_TEST_DATA vers un fichier CSV")
    with chemin.open(newline="", encoding="utf-8") as fichier:
        return [ligne["text"] for ligne in csv.DictReader(fichier)]


def main():
    chrono("imports")
    textes = lire_textes()
    chrono(f"lecture de {len(textes)} textes")

    gpu = torch.cuda.is_available()
    peripherique = "cuda" if gpu else "cpu"
    taille_lot = TAILLE_LOT_GPU if gpu else TAILLE_LOT_CPU

    tokeniseur = AutoTokenizer.from_pretrained(DOSSIER_MINILM)
    # use_kernels=False : pas de telechargement depuis le Hub (pas d'internet a l'evaluation)
    modele = AutoModelForSequenceClassification.from_pretrained(DOSSIER_MINILM, use_kernels=False)
    modele = (modele.half() if gpu else modele).to(peripherique).eval()
    chrono(f"chargement du MiniLM sur {peripherique}")

    ordre = sorted(range(len(textes)), key=lambda i: len(textes[i]))
    predictions = [0] * len(textes)
    with torch.inference_mode():
        for depart in range(0, len(ordre), taille_lot):
            indices = ordre[depart : depart + taille_lot]
            entrees = tokeniseur(
                [textes[i] for i in indices],
                truncation=True,
                max_length=MAX_TOKENS,
                padding=True,
                return_tensors="pt",
            ).to(peripherique)
            for i, prediction in zip(indices, modele(**entrees).logits.argmax(-1).tolist()):
                predictions[i] = prediction
    chrono("prediction du MiniLM")

    Path("predictions.json").write_text(json.dumps({"predictions": predictions}))
    chrono("fin")


if __name__ == "__main__":
    main()
