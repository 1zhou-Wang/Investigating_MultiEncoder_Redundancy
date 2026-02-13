#!/bin/bash


torchrun --nproc-per-node=1 run.py \
    --model llava_v1.5_13b \
    --data MMMU_DEV_VAL \
    --judge qwen-plus \
    --work-dir outputs \
    --reuse \
    --verbose

