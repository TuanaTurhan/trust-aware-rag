#!/bin/bash
#SBATCH --job-name=verify_auto
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram
#SBATCH --qos=short
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|h100|a40|l40s|rtx8000"
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --output=logs/verify_cand_%j.txt

# VERIFY step 3: second candidate from the contradicting subject passages only,
# then NLI scores for that candidate.
set -e
module load python/3.11.7
source /work/pi_ssahoo1_quinnipiac_edu/Tuana/baselines/CRAG/crag_env/bin/activate
export HF_HOME=/work/pi_ssahoo1_quinnipiac_edu/Tuana/hf_cache
MODELS=/work/pi_ssahoo1_quinnipiac_edu/Tuana/models
INPUTS=/work/pi_ssahoo1_quinnipiac_edu/Tuana/experiments/popqa_conflict/crag_inputs
CRAG=/work/pi_ssahoo1_quinnipiac_edu/Tuana/baselines/CRAG
nvidia-smi
for V in clean conflict; do
  D=$INPUTS/$V
  echo "===== $V: second candidate ====="
  cd $CRAG/scripts
  python CRAG_Inference_fixed.py \
    --generator_path $MODELS/selfrag_llama2_7b \
    --evaluator_path $MODELS/crag_evaluator \
    --input_file $D/test.txt \
    --output_file $D/verify_alt_auto.txt \
    --internal_knowledge_path $D/verify_knowledge_auto \
    --external_knowledge_path $D/incorrect \
    --combined_knowledge_path $D/ambiguous \
    --task popqa --method crag --device cuda:0 \
    --ndocs 10 --batch_size 8 \
    --upper_threshold 0.592 --lower_threshold 0.995 \
    --force_flag 2
done
echo "===== NLI for the second candidate ====="
cd $CRAG
python ../../experiments/popqa_conflict/nli_answer_signal.py verify_alt_auto.txt nli_alt_auto.json
echo "===== done ====="
