import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from plyfile import PlyData
from dataset import MiniChallengeDataset
from models import PointNetSeg, RandLANetSeg

def get_args():
    parser = argparse.ArgumentParser(description='Train 3D Semantic Segmentation')
    
    # Model selection
    parser.add_argument('--model', type=str, default='pointnet', choices=['pointnet', 'randlanet'],
                        help='Model to use: pointnet or randlanet')
    
    # Dataset
    parser.add_argument('--dataset', type=str, default='./training',
                        help='Path to dataset folder containing .ply files')
    parser.add_argument('--num_points', type=int, default=4096,
                        help='Number of points per block')
    parser.add_argument('--block_size', type=float, default=2.0,
                        help='Block size for training')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--workers', type=int, default=4,
                        help='Number of workers for dataloader')
    parser.add_argument('--save_freq', type=int, default=10,
                        help='Save checkpoint frequency')
    parser.add_argument('--output_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')
    
    return parser.parse_args()

def main():
    args = get_args()
    
    print(f"Configurations: {args}")

    # Prepare dataset
    if not os.path.exists(args.dataset):
        raise FileNotFoundError(f"Dataset path not found: {args.dataset}")
        
    # List all .ply files in the dataset directory
    train_files = [os.path.join(args.dataset, f) for f in os.listdir(args.dataset) if f.endswith('.ply')]

    if not train_files:
        raise ValueError(f"No .ply files found in {args.dataset}")
        
    print(f"Found {len(train_files)} training files in {args.dataset}")
    
    # Initialize dataset and dataloader
    dataset = MiniChallengeDataset(train_files, num_points=args.num_points, block_size=args.block_size)
    
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, 
                            num_workers=args.workers, pin_memory=True)
    
    # Initialize device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Select model
    if args.model == 'pointnet':
        model = PointNetSeg(num_classes=7).to(device)
    elif args.model == 'randlanet':
        model = RandLANetSeg(num_classes=7).to(device)
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # Ignore class 0 (unclassified) in Loss calculation
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    # Create output directory
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    print(f"Start training {args.model}...")
    
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        
        for i, (points, labels) in enumerate(dataloader):
            points, labels = points.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(points)  # [B, 7, N]
            
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if (i + 1) % 100 == 0:
                 print(f"Epoch [{epoch+1}/{args.epochs}] Batch [{i+1}/{len(dataloader)}] Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1:03d} | Average Loss: {avg_loss:.4f}")
        
        # Save weights
        if (epoch + 1) % args.save_freq == 0:
            save_path = os.path.join(args.output_dir, f"{args.model}_epoch_{epoch+1}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"--> Weights saved: {save_path}")

if __name__ == '__main__':
    main()
