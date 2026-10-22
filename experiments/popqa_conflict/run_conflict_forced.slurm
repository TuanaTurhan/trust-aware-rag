#!/bin/bash
#SBATCH --job-name=conflict_forced
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram,gpu,gpu-preempt
#SBATCH --qos=short
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|h100|a40|l40s|rtx8000"
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --output=logs/conflict_forced_%j.txt

# Forced-action runs on PopQA-Conflict v1 (clean and conflict variants):
# 2 = internal knowledge only, 1 = combined, 0 = web only.
# Uses the knowledge files written by run_conflict_popqa.slurm.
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
  for F in 2 1 0; do
    echo "===== $V: force_flag $F ====="
    python CRAG_Inference_fixed.py \
      --generator_path $MODELS/selfrag_llama2_7b \
      --evaluator_path $MODELS/crag_evaluator \
      --input_file $D/test.txt \
      --output_file $D/output_force$F.txt \
      --internal_knowledge_path $D/correct \
      --external_knowledge_path $D/incorrect \
      --combined_knowledge_path $D/ambiguous \
      --task popqa --method crag --device cuda:0 \
      --ndocs 10 --batch_size 8 \
      --upper_threshold 0.592 --lower_threshold 0.995 \
      --force_flag $F
  done
done
echo "===== done ====="
