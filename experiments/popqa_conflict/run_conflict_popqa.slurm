#!/bin/bash
#SBATCH --job-name=conflict_popqa
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram,gpu,gpu-preempt
#SBATCH --qos=short
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|h100|a40|l40s|rtx8000"
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --output=logs/conflict_popqa_%j.txt

# CRAG on PopQA-Conflict v1: clean and conflict variants of the same questions.
# For each variant: knowledge refinement (selection mode), combined knowledge, CRAG inference.
set -e
module load python/3.11.7
source /work/pi_ssahoo1_quinnipiac_edu/Tuana/baselines/CRAG/crag_env/bin/activate
export HF_HOME=/work/pi_ssahoo1_quinnipiac_edu/Tuana/hf_cache

MODELS=/work/pi_ssahoo1_quinnipiac_edu/Tuana/models
INPUTS=/work/pi_ssahoo1_quinnipiac_edu/Tuana/experiments/popqa_conflict/crag_inputs
cd /work/pi_ssahoo1_quinnipiac_edu/Tuana/baselines/CRAG/scripts
nvidia-smi

for V in clean conflict; do
  D=$INPUTS/$V
  echo "===== $V: knowledge refinement ====="
  python internal_knowledge_preparation.py \
    --model_path $MODELS/crag_evaluator \
    --input_queries $D/queries.txt \
    --input_retrieval $D/retrieval.txt \
    --decompose_mode selection \
    --output_file $D/correct \
    --device cuda:0

  echo "===== $V: combined knowledge ====="
  python -c "
c = [l.strip()[1:] for l in open('$D/correct')]
w = [l.strip()[1:] for l in open('$D/incorrect')]
assert len(c) == len(w), (len(c), len(w))
open('$D/ambiguous', 'w').write('\n'.join('Knowledge1: ' + a + ' [sep] Knowledge2: ' + b for a, b in zip(c, w)))
print('ambiguous lines:', len(c))
"

  echo "===== $V: CRAG inference ====="
  python CRAG_Inference_fixed.py \
    --generator_path $MODELS/selfrag_llama2_7b \
    --evaluator_path $MODELS/crag_evaluator \
    --input_file $D/test.txt \
    --output_file $D/output_crag.txt \
    --internal_knowledge_path $D/correct \
    --external_knowledge_path $D/incorrect \
    --combined_knowledge_path $D/ambiguous \
    --task popqa --method crag --device cuda:0 \
    --ndocs 10 --batch_size 8 \
    --upper_threshold 0.592 --lower_threshold 0.995
done
echo "===== done ====="
