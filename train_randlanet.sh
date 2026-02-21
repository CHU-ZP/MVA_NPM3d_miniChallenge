#!/bin/bash

# Training RandLA-Net
echo "Starting RandLA-Net training..."
python train.py \
    --model randlanet \
    --dataset ./training \
    --batch_size 4 \
    --epochs 50 \
    --lr 0.001 \
    --output_dir ./checkpoints/randlanet
