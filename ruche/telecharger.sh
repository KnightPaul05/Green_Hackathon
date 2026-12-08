#!/bin/bash
# Telecharge des modeles Hugging Face dans le cache du workdir, sur le noeud de connexion (qui a internet).
# Utilisation : bash ruche/telecharger.sh FacebookAI/xlm-roberta-large [autre/modele ...]
set -euo pipefail
export UV_CACHE_DIR="$WORKDIR/.cache/uv"
export HF_HOME="$WORKDIR/.cache/huggingface"
export PATH="$HOME/.local/bin:$PATH"
for nom in "$@"; do
    uv run --locked python -c "
from transformers import AutoModelForSequenceClassification, AutoTokenizer
AutoTokenizer.from_pretrained('$nom'); AutoModelForSequenceClassification.from_pretrained('$nom', num_labels=2)
print('ok : $nom')
"
done
