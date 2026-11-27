#!/bin/bash
#SBATCH --job-name=nli_web
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram
#SBATCH --qos=short
#SBATCH --constraint="a100|h100|a40|l40s|rtx8000"
#SBATCH --gpus=1
#SBATCH --mem=31G
#SBATCH --time=01:00:00
#SBATCH --output=logs/nli_web_%j.txt

module load python/3.11.7
source /work/pi_ssahoo1_quinnipiac_edu/Tuana/baselines/CRAG/crag_env/bin/activate
export HF_HOME=/work/pi_ssahoo1_quinnipiac_edu/Tuana/hf_cache
cd /work/pi_ssahoo1_quinnipiac_edu/Tuana/baselines/CRAG
python ../../experiments/popqa_conflict/nli_web_signal.py
echo "===== done ====="
