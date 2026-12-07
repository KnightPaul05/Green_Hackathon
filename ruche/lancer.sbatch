#!/bin/bash
# Lance un script Python du projet sur un GPU de Ruche.
# Utilisation, depuis la racine du depot sur Ruche :
#   sbatch ruche/lancer.sbatch traduire.py
#   sbatch ruche/lancer.sbatch entrainer_minilm.py --donnees-supplementaires data/train_traduit.csv
# Suivi : squeue -u $USER   |   journal : tail -f ruche_<numero>.log
#SBATCH --job-name=greenhack
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=ruche_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# Caches dans le workdir : le home est limite a 10 Go
export UV_CACHE_DIR="$WORKDIR/.cache/uv"
export HF_HOME="$WORKDIR/.cache/huggingface"
# Les noeuds de calcul n'ont pas forcement internet : tout est telecharge avant, sur le noeud de connexion
export HF_HUB_OFFLINE=1
export PATH="$HOME/.local/bin:$PATH"

echo "Noeud : $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run --locked python "$@"
