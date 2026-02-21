#!/bin/bash

# Activate your python environment if needed
# source /path/to/your/venv/bin/activate

# Example 1: Train PointNet
echo "Training PointNet..."
/home/zepeng/miniconda3/envs/pl3d_env/bin/python train.py \
    --model pointnet \
    --dataset ./training \
    --batch_size 8 \
    --epochs 50 \
    --lr 0.001 \
    --output_dir ./checkpoints/pointnet


# Example 2: Train RandLA-Net (commented out)
# echo "Training RandLA-Net..."
# /home/zepeng/miniconda3/envs/pl3d_env/bin/python train.py \
#     --model randlanet \
#     --dataset ./training \
#     --batch_size 4 \
#     --epochs 50 \
#     --lr 0.001 \
#     --output_dir ./checkpoints/randlanet
