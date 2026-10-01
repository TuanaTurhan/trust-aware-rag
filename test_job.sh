#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --mem=16G
#SBATCH --output=test_output.txt

module load python/3.10.14
source /work/pi_ssahoo1_quinnipiac_edu/Tuana/trustrag_env/bin/activate
python3 test_gpu.py
