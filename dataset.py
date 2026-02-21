import numpy as np
import torch
from torch.utils.data import Dataset
from plyfile import PlyData
import os

class MiniChallengeDataset(Dataset):
    def __init__(self, file_paths, num_points=4096, block_size=2.0):
        self.num_points = num_points
        self.block_size = block_size
        self.points = []
        self.labels = []
        
        print(f"Loading {len(file_paths)} point cloud files...")
        for path in file_paths:
            plydata = PlyData.read(path)
            x = plydata['vertex']['x']
            y = plydata['vertex']['y']
            z = plydata['vertex']['z']
            pts = np.vstack([x, y, z]).T.astype(np.float32)
            
            # Compatible label naming
            props = [p.name for p in plydata['vertex'].properties]
            if 'class' in props:
                lbls = plydata['vertex']['class'].astype(np.int64)
            elif 'label' in props:
                lbls = plydata['vertex']['label'].astype(np.int64)
            else:
                lbls = np.zeros(len(pts), dtype=np.int64)
                
            self.points.append(pts)
            self.labels.append(lbls)
            
    def __len__(self):
        # Define the number of batches sampled per epoch
        return 1000 

    def __getitem__(self, idx):
        # Randomly select a point cloud file
        pc_idx = np.random.randint(len(self.points))
        pc = self.points[pc_idx]
        lbl = self.labels[pc_idx]
        
        # Randomly select a center point and crop a 2m x 2m local block
        center_idx = np.random.randint(len(pc))
        center = pc[center_idx]
        
        # Calculate distance and crop the block
        mask = np.sum((pc[:, :2] - center[:2]) ** 2, axis=1) < (self.block_size ** 2)
        block_pc = pc[mask]
        block_lbl = lbl[mask]
        
        # If there are too few points in the block, resample with replacement; if too many, discard randomly
        if len(block_pc) == 0:
            block_pc = np.zeros((self.num_points, 3), dtype=np.float32)
            block_lbl = np.zeros(self.num_points, dtype=np.int64)
        else:
            choice = np.random.choice(len(block_pc), self.num_points, replace=len(block_pc) < self.num_points)
            block_pc = block_pc[choice]
            block_lbl = block_lbl[choice]
            
        # Center coordinates (improve network learning efficiency)
        block_pc = block_pc - block_pc.mean(axis=0)
        
        # PyTorch convolution requires shape (C, N)
        return torch.from_numpy(block_pc.T), torch.from_numpy(block_lbl)
