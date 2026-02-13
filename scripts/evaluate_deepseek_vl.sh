#!/bin/bash

torchrun --nproc-per-node=1 run.py \
    --model deepseek_vl_1.3b \
    --data MME \
    --judge qwen-plus \
    --work-dir outputs \
    --reuse \
    --verbose