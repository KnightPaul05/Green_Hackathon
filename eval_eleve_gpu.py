"""Script d'inference soumis : eleve distille, vocabulaire elague, sur GPU, sans transformers.

Tout ce qui tourne ici est mesure. Par rapport a eval_minilm_gpu.py :
- pas d'import de transformers (BERT reecrit dans bert_minimal.py : torch + tokenizers seulement) ;
- modele elague et en float16 : beaucoup plus leger a charger ;
- memes optimisations de calcul : demi-precision, gros lots tries par longueur.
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

# bert_minimal.py est a cote de ce script : on l'ajoute au chemin quel que soit le mode de lancement
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bert_minimal  # noqa: E402

ECHANTILLON = Path("data/sample.csv")
DOSSIER_MODELE = Path("models/v2_distille2_elague")
MAX_TOKENS = 128
# Le test est equilibre (50 % safe, 50 % unsafe : la baseline "toujours 0" fait 50 %).
# Si True, on classe unsafe exactement la moitie des textes, ceux dont la marge
# (logit unsafe - logit safe) est la plus forte, au lieu d'utiliser le seuil 0.
# Corrige un eventuel biais du modele sur une distribution de test differente.
EQUILIBRER = False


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
    modele, tokeniseur, correspondance = bert_minimal.charger(
        DOSSIER_MODELE, peripherique, demi_precision=gpu, max_tokens=MAX_TOKENS
    )
    chrono(f"chargement du modele sur {peripherique}")

    logits = bert_minimal.predire_logits(
        modele, tokeniseur, correspondance, textes, peripherique, taille_lot=512 if gpu else 64
    )
    marges = logits[:, 1] - logits[:, 0]
    taux_brut = float((marges > 0).mean())
    if EQUILIBRER:
        # Rang de chaque texte par marge croissante : la moitie superieure est classee unsafe
        rangs = marges.argsort().argsort()
        predictions = (rangs >= len(marges) // 2).astype(int).tolist()
    else:
        predictions = (marges > 0).astype(int).tolist()
    chrono(f"prediction (part unsafe avec le seuil 0 : {taux_brut:.3f}, equilibrage : {EQUILIBRER})")

    Path("predictions.json").write_text(json.dumps({"predictions": predictions}))
    chrono("fin")


if __name__ == "__main__":
    main()
