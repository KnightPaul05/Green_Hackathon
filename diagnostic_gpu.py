"""Script de diagnostic a soumettre une fois : la machine d'evaluation a-t-elle un GPU utilisable ?

Il affiche dans les logs la sortie de nvidia-smi et ce que voit PyTorch,
puis ecrit des predictions toutes a 0 (accuracy 50 %, attendu).
Lire le resultat avec : uvx greenaihack@latest logs <id de la soumission>

N'affiche aucune ligne du test, seulement leur nombre.
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path


def afficher_nvidia_smi():
    try:
        sortie = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30)
        print("nvidia-smi :\n" + (sortie.stdout or sortie.stderr))
    except FileNotFoundError:
        print("nvidia-smi introuvable : pas de pilote NVIDIA visible")


def afficher_torch():
    try:
        import torch
    except ImportError:
        print("PyTorch non installe dans l'environnement d'evaluation")
        return
    print(f"PyTorch {torch.__version__}, build CUDA : {torch.version.cuda}")
    print(f"torch.cuda.is_available() : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU : {torch.cuda.get_device_name(0)}")


def main():
    afficher_nvidia_smi()
    afficher_torch()
    print(f"Coeurs CPU visibles : {os.cpu_count()}")

    chemin = Path(os.environ.get("GREENAIHACK_TEST_DATA") or "data/sample.csv")
    if not chemin.is_file():
        sys.exit(f"{chemin} introuvable")
    with chemin.open(newline="", encoding="utf-8") as fichier:
        nb_lignes = sum(1 for _ in csv.DictReader(fichier))
    print(f"Lignes de test : {nb_lignes}")
    Path("predictions.json").write_text(json.dumps({"predictions": [0] * nb_lignes}))


if __name__ == "__main__":
    main()
