#!/bin/bash
torchrun --nproc-per-node=4 run.py \
    --model Eagle2-9B \
    --data MMVP RealWorldQA CV-Bench-2D CV-Bench-3D \
    --judge qwen-plus \
    --work-dir outputs \
    --reuse \
    --verbose