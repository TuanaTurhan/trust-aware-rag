#!/bin/bash
#SBATCH --job-name=nli_signal
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram,gpu,gpu-preempt
#SBATCH --qos=short
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|h100|a40|l40s|rtx8000"
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --output=logs/nli_signal_%j.txt

# Conflict signal v1: answer-conditioned NLI on PopQA-Conflict v1 (clean and conflict).
set -e
module load python/3.11.7
source /work/pi_ssahoo1_quinnipiac_edu/Tuana/baselines/CRAG/crag_env/bin/activate
export HF_HOME=/work/pi_ssahoo1_quinnipiac_edu/Tuana/hf_cache
cd /work/pi_ssahoo1_quinnipiac_edu/Tuana/baselines/CRAG
nvidia-smi
python ../../experiments/popqa_conflict/nli_conflict_signal.py
echo "===== done ====="
