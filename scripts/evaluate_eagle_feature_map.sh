# !/bin/bash
torchrun --nproc-per-node=8 run.py \
    --model Eagle-X5-7B \
    --data MME  \
    --judge qwen-plus \
    --work-dir outputs \
    --reuse \
    --verbose

# python /mnt/petrelfs/wangyizhou1/MER/VLMEvalKit/scripts/compute_cka_from_rank_pickles.py \
#   --input-dir /mnt/petrelfs/wangyizhou1/MER/VLMEvalKit/features/eagle_x4_8b_mme \
#   --num-encoders 4 \
#   --out-csv eagle_x4_8b_cka.csv