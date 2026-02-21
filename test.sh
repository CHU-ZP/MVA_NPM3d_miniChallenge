#!/bin/bash

# Example testing script
# Adjust checkpoints path and model type

echo "Testing PointNet..."
python test.py \
    --model pointnet \
    --checkpoint ./checkpoints/pointnet/pointnet_epoch_50.pth \
    --test_file ./test/MiniDijon9.ply \
    --output_dir ./predictions \
    --block_size 2.0 \
    --stride 1.0

# echo "Testing RandLA-Net..."
# python test.py \
#     --model randlanet \
#     --checkpoint ./checkpoints/randlanet/randlanet_epoch_50.pth \
#     --test_file ./test/MiniDijon9.ply \
#     --output_dir ./predictions \
#     --block_size 2.0 \
#     --stride 1.0
