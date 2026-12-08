#!/bin/bash
# Pipeline complet de la nuit, sur un A100 :
#   1. professeur XLM-R-large (80 % + traductions) ;
#   2. distillation vers le MiniLM, mode validation : mesure honnete de l'eleve ;
#   3. distillation finale sur 100 % des donnees ;
#   4. elagage du vocabulaire (verification sur la validation, puis modele final).
# Prerequis : models/xlmr_traduit, data/train.csv, data/train_traduit.csv,
#             et bash ruche/telecharger.sh FacebookAI/xlm-roberta-large lance avant.
# Lancement : sbatch ruche/pipeline_distillation.sbatch
# Resume a la fin : grep -A 30 "RESUME" pipeline_<numero>.log
#SBATCH --job-name=distillation
#SBATCH --partition=gpua100
#SBATCH --exclude=ruche-gpu16
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=pipeline_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export UV_CACHE_DIR="$WORKDIR/.cache/uv"
export HF_HOME="$WORKDIR/.cache/huggingface"
export HF_HUB_OFFLINE=1
export PATH="$HOME/.local/bin:$PATH"
mkdir -p journaux
lancer() { uv run --locked python "$@"; }
ELEVE="${ELEVE:-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2}"
OPTIONS_TEST="${OPTIONS_TEST:-}"  # vide en vrai ; sert seulement a tester le pipeline en petit

echo "Noeud : $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "=== 1. Professeur XLM-R-large ==="
if [ ! -f models/xlmr_large/model.safetensors ]; then
    lancer entrainer_minilm.py --modele FacebookAI/xlm-roberta-large --sortie models/xlmr_large \
        --taux-apprentissage 1e-5 --epoques 4 --taille-lot 32 \
        --donnees-supplementaires data/train_traduit.csv | tee journaux/professeur_large.txt
fi
# Un XLM-R-large qui ne decolle pas reste vers 0,5 : on ne le garde comme professeur que s'il est bon
ACC_LARGE=$(grep -oP "Meilleure accuracy de validation : \K[0-9.]+" journaux/professeur_large.txt || echo 0)
PROFESSEURS="models/xlmr_traduit"
if python3 -c "import sys; sys.exit(0 if float('$ACC_LARGE') >= 0.90 else 1)"; then
    PROFESSEURS="models/xlmr_large models/xlmr_traduit"
fi
echo "Accuracy du professeur large : $ACC_LARGE -> professeurs retenus : $PROFESSEURS"

echo "=== 2. Distillation, mode validation ==="
lancer distiller.py --professeurs $PROFESSEURS --eleve "$ELEVE" --donnees-supplementaires data/train_traduit.csv \
    --sortie models/eleve_val $OPTIONS_TEST | tee journaux/eleve_val.txt

echo "=== 3. Distillation finale sur 100 % des donnees ==="
lancer distiller.py --professeurs $PROFESSEURS --eleve "$ELEVE" --donnees-supplementaires data/train_traduit.csv \
    --sortie models/eleve_final --tout-le-train $OPTIONS_TEST | tee journaux/eleve_final.txt

echo "=== 4. Elagage du vocabulaire ==="
lancer elaguer_vocabulaire.py --modele models/eleve_val --sortie models/eleve_val_elague \
    --textes data/train_traduit.csv --verifier | tee journaux/elagage_verification.txt
lancer elaguer_vocabulaire.py --modele models/eleve_final --sortie models/eleve_elague \
    --textes data/train.csv data/train_traduit.csv | tee journaux/elagage_final.txt

echo "=== RESUME ==="
echo "Professeur large : $ACC_LARGE"
grep -E "^(professeur|ensemble|eleve)" journaux/eleve_val.txt || true
grep -E "Meilleure estimation" journaux/eleve_val.txt || true
cat journaux/elagage_verification.txt
grep -E "Taille" journaux/elagage_final.txt || true
echo "Modele a soumettre : models/eleve_elague"
