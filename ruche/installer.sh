#!/bin/bash
# Installation sur le noeud de connexion de Ruche (qui a internet), une seule fois.
# Utilisation, depuis la racine du depot sur Ruche :  bash ruche/installer.sh
set -euo pipefail

export UV_CACHE_DIR="$WORKDIR/.cache/uv"
export HF_HOME="$WORKDIR/.cache/huggingface"
export PATH="$HOME/.local/bin:$PATH"

# 1. uv, installe dans le home de l'utilisateur
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Environnement du projet (PyTorch CUDA compris, d'apres uv.lock)
uv sync --locked

# 3. Telechargement des modeles, pour que les jobs puissent tourner hors ligne
uv run --locked python -c "
from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer
for nom in ['facebook/nllb-200-distilled-600M']:
    AutoTokenizer.from_pretrained(nom); AutoModelForSeq2SeqLM.from_pretrained(nom)
for nom in ['sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', 'FacebookAI/xlm-roberta-base']:
    AutoTokenizer.from_pretrained(nom); AutoModelForSequenceClassification.from_pretrained(nom, num_labels=2)
print('Modeles telecharges dans', '$HF_HOME')
"
