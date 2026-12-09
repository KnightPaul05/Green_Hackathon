"""Script d'inference soumis : ensemble de deux petits modeles (MiniLM + e5-small), sur GPU.

Les deux modeles ont la meme taille mais ont ete pre-entraines differemment : ils ne se
trompent pas sur les memes textes. Moyenner leurs logits a donne +1,4 point en validation
(0,909 contre 0,895 et 0,900), pour environ deux fois le temps de prediction.

Memes optimisations que eval_eleve_gpu.py : pas de transformers, modeles elagues en float16,
lots tries par longueur. L'evaluation fournit GREENAIHACK_TEST_DATA ; ecrit predictions.json.
"""

import time

DEBUT_SCRIPT = time.perf_counter()

import csv  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

# bert_minimal.py est a cote de ce script : on l'ajoute au chemin quel que soit le mode de lancement
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bert_minimal  # noqa: E402

ECHANTILLON = Path("data/sample.csv")
DOSSIERS_MODELES = [Path("models/v2_elague"), Path("models/e5_v2_elague")]
MAX_TOKENS = 128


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
    total = None
    for dossier in DOSSIERS_MODELES:
        modele, tokeniseur, correspondance = bert_minimal.charger(
            dossier, peripherique, demi_precision=gpu, max_tokens=MAX_TOKENS
        )
        logits = bert_minimal.predire_logits(
            modele, tokeniseur, correspondance, textes, peripherique, taille_lot=512 if gpu else 64
        )
        total = logits if total is None else total + logits
        del modele
        chrono(f"modele {dossier.name} : charge et applique")

    predictions = total.argmax(1).tolist()
    Path("predictions.json").write_text(json.dumps({"predictions": predictions}))
    chrono("fin")


if __name__ == "__main__":
    main()
