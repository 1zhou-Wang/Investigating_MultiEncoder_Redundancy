#!/bin/bash
#SBATCH -J evaluate_eagle_x4_8b_average-job
#SBATCH -o evaluate_eagle_x4_8b_average-%j.out
#SBATCH -e evaluate_eagle_x4_8b_average-%j.err

torchrun --nproc-per-node=8 run.py \
    --model Eagle-X5-7B \
    --data MME \
    --judge qwen-plus \
    --work-dir outputs \
    --verbose