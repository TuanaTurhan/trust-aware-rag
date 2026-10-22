#!/bin/bash
#SBATCH --job-name=force2conf_popqa
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram,gpu,gpu-preempt
#SBATCH --qos=short
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|h100|a40|l40s|rtx8000"
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --output=logs/force2conf_popqa_%j.txt

module load python/3.11.7
source /work/pi_ssahoo1_quinnipiac_edu/Tuana/baselines/CRAG/crag_env/bin/activate
export HF_HOME=/work/pi_ssahoo1_quinnipiac_edu/Tuana/hf_cache

cd /work/pi_ssahoo1_quinnipiac_edu/Tuana/baselines/CRAG/scripts
nvidia-smi

python CRAG_Inference_fixed.py \
  --generator_path /work/pi_ssahoo1_quinnipiac_edu/Tuana/models/selfrag_llama2_7b \
  --evaluator_path /work/pi_ssahoo1_quinnipiac_edu/Tuana/models/crag_evaluator \
  --input_file ../data/popqa/test_popqa.txt \
  --output_file ../data/popqa/output/force2conf_selfrag7b.txt \
  --internal_knowledge_path ../data/popqa/ref/correct \
  --external_knowledge_path ../data/popqa/ref/incorrect \
  --combined_knowledge_path ../data/popqa/ref/ambiguous \
  --task popqa --method crag --device cuda:0 \
  --ndocs 10 --batch_size 8 \
  --upper_threshold 0.592 --lower_threshold 0.995 --force_flag 2
