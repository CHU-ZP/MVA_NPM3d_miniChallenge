# 3D Semantic Segmentation Benchmark (MVA Mini-Challenge)

This repository contains a PyTorch implementation for 3D Semantic Segmentation on the Mini-Challenge dataset (NPM3D). It provides a complete pipeline for training and testing deep learning models on large-scale point clouds.

## 📓 Google Colab Notebook

Run the full pipeline (training + inference) directly in your browser — no local setup required:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://drive.google.com/file/d/17bCG-QroBAg3h9OquhoPUtIbgiN3fQnQ/view?usp=sharing)

> **Note:** Upload your `.ply` data files when prompted in Section 2 of the notebook.

## 🚀 Supported Models

1.  **PointNet** (Baseline): A pioneer deep learning network for 3D point clouds.
2.  **RandLA-Net** (Advanced): An efficient and lightweight neural network for large-scale point cloud segmentation.

## 📋 Prerequisites

*   Python 3.8+
*   CUDA-enabled GPU (recommended)

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/CHU-ZP/MVA_NPM3d_miniChallenge.git
    cd Benchmark_MVA
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## 📂 Project Structure

```
Benchmark_MVA/
├── dataset.py            # Dataset loader (MiniChallengeDataset)
├── models.py             # Model definitions (PointNetSeg, RandLANetSeg)
├── train.py              # Main training script
├── test.py               # Main testing/inference script
├── train_pointnet.sh     # Helper script to train PointNet
├── train_randlanet.sh    # Helper script to train RandLA-Net
├── test.sh               # Helper script to run inference
├── training/             # Place your training .ply files here
│   ├── MiniLille1.ply
│   └── MiniLille2.ply
├── test/                 # Place your test .ply files here
│   └── MiniDijon9.ply
├── checkpoints/          # Saved model weights
└── predictions/          # Inference output files
```

## 🚄 Training

You can train models using the provided shell scripts or by running `train.py` directly.

**Option 1: Using Scripts (Recommended)**

*   **Train PointNet:**
    ```bash
    ./train_pointnet.sh
    ```
*   **Train RandLA-Net:**
    ```bash
    ./train_randlanet.sh
    ```

**Option 2: Custom Command**

```bash
python train.py \
    --model pointnet \
    --dataset ./training \
    --batch_size 8 \
    --epochs 50 \
    --lr 0.001 \
    --block_size 2.0 \
    --num_points 4096 \
    --output_dir ./checkpoints/my_experiment
```

### Key Arguments
*   `--model`: `pointnet` or `randlanet`
*   `--dataset`: Path to the folder containing training `.ply` files.
*   `--block_size`: Size of the local block (in meters) cropped for training.
*   `--num_points`: Number of points sampled per block.

## 🧪 Testing (Inference)

The testing script performs sliding-window inference on a full point cloud file and saves the result as a new `.ply` file with a `label` field.

**Using Script:**

```bash
./test.sh
```

**Custom Command:**

```bash
python test.py \
    --model pointnet \
    --checkpoint ./checkpoints/pointnet/pointnet_epoch_50.pth \
    --test_file ./test/MiniDijon9.ply \
    --output_dir ./predictions \
    --block_size 2.0 \
    --stride 1.0
```

The output file will be saved in `predictions/` (e.g., `MiniDijon9_pred.ply`).

## 📊 Dataset Format

The code expects standard `.ply` files with the following vertex properties:
*   `x`, `y`, `z`: Coordinates (float)
*   `class` or `label`: Semantic label (integer, for training only)

## 📝 Notes

*   **Data Preparation:** Ensure your training data is in the `training/` folder.
*   **Environment:** It is recommended to use a virtual environment (conda or venv).
