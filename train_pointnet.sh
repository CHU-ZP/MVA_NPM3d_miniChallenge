#!/bin/bash

# Training PointNet
echo "Starting PointNet training..."
python train.py \
    --model pointnet \
    --dataset ./training \
    --batch_size 8 \
    --epochs 50 \
    --lr 0.001 \
    --output_dir ./checkpoints/pointnet
