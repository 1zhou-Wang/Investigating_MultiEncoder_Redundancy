#!/bin/bash

torchrun --nproc-per-node=1 run.py \
    --model Eagle2-9B \
    --data MME \
    --judge qwen-plus \
    --work-dir outputs \
    --reuse \
    --verbose

