import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from plyfile import PlyData, PlyElement
from models import PointNetSeg, RandLANetSeg
from tqdm import tqdm

def get_args():
    parser = argparse.ArgumentParser(description='Test 3D Semantic Segmentation')
    
    # Model selection
    parser.add_argument('--model', type=str, default='pointnet', choices=['pointnet', 'randlanet'],
                        help='Model to use: pointnet or randlanet')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to the model checkpoint')
    
    # Dataset
    parser.add_argument('--test_file', type=str, default='./test/MiniDijon9.ply',
                        help='Path to the test .ply file')
    parser.add_argument('--num_points', type=int, default=4096,
                        help='Number of points per block')
    parser.add_argument('--block_size', type=float, default=2.0,
                        help='Block size for testing (radius/size)')
    parser.add_argument('--stride', type=float, default=1.0,
                        help='Stride for sliding window')
    
    # Output
    parser.add_argument('--output_dir', type=str, default='./predictions',
                        help='Directory to save predictions')
    
    return parser.parse_args()

def main():
    args = get_args()
    
    # Check device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load Model
    if args.model == 'pointnet':
        model = PointNetSeg(num_classes=7).to(device)
    elif args.model == 'randlanet':
        model = RandLANetSeg(num_classes=7).to(device)
    else:
        raise ValueError(f"Unknown model: {args.model}")
        
    # Load Weights
    print(f"Loading weights from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()
    
    # Load Test File
    print(f"Loading test file: {args.test_file}")
    plydata = PlyData.read(args.test_file)
    x = plydata['vertex']['x']
    y = plydata['vertex']['y']
    z = plydata['vertex']['z']
    points = np.vstack([x, y, z]).T.astype(np.float32)
    
    num_total_points = len(points)
    print(f"Total points: {num_total_points}")
    
    # Initialize probabilities storage
    # We will accumulate logits/probabilities here. Shape: [N, 7]
    # To handle overlapping blocks, we verify counts
    inputs_points = points
    probs = np.zeros((num_total_points, 7), dtype=np.float32)
    counts = np.zeros(num_total_points, dtype=np.float32)
    
    # Grid/Sliding Window Generation
    # Since exact sliding window in 3D is expensive, we sample grid centers
    min_coord = points.min(0)
    max_coord = points.max(0)
    
    # Define grid steps
    step = args.stride
    x_range = np.arange(min_coord[0], max_coord[0] + step, step)
    y_range = np.arange(min_coord[1], max_coord[1] + step, step)
    
    # Collect centers
    grid_centers = []
    for gx in x_range:
        for gy in y_range:
             grid_centers.append([gx, gy, 0]) # z is ignored for 2D grid logic usually, but let's check z range too if needed. 
             # Usually for outdoor scenes, we iterate X/Y. 
             # Let's iterate over actual points to find valid centers to avoid empty space processing?
             # But grid is simpler. Let's stick to X/Y grid and find points near it.

    print(f"Dividing cloud into approx {len(grid_centers)} blocks...")
    
    # Inference Loop
    with torch.no_grad():
        for center in tqdm(grid_centers):
            # Find points in block
            # Simple squared distance in 2D (cylindrical block)
            dx = points[:, 0] - center[0]
            dy = points[:, 1] - center[1]
            # dist_sq = dx**2 + dy**2
            # mask = dist_sq < args.block_size**2
            
            # Or rectangular block for efficiency?
            # Let's use the same logic as training: squared distance in 2D
            # But wait, training uses:
            # mask = np.sum((pc[:, :2] - center[:2]) ** 2, axis=1) < (self.block_size ** 2)
            
            # To speed up, we can filter by bounding box first
            x_cond = (points[:, 0] >= center[0] - args.block_size) & (points[:, 0] <= center[0] + args.block_size)
            y_cond = (points[:, 1] >= center[1] - args.block_size) & (points[:, 1] <= center[1] + args.block_size)
            mask_box = x_cond & y_cond
            
            if not np.any(mask_box):
                continue
                
            block_indices = np.where(mask_box)[0]
            block_points = points[block_indices]
            
            # Further filter by radius? If huge cloud, maybe not needed if block_size is small rect.
            # But let's be consistent with training if possible.
            # Training:
            # mask = np.sum((pc[:, :2] - center[:2]) ** 2, axis=1) < (self.block_size ** 2)
            
            # Sampling strategy
            if len(block_points) < 10: # Skip empty/sparse blocks
                continue
                
            # Need fixed number of points
            if len(block_points) >= args.num_points:
                choice = np.random.choice(len(block_points), args.num_points, replace=False)
            else:
                choice = np.random.choice(len(block_points), args.num_points, replace=True)
            
            # Original context indices
            current_indices = block_indices[choice]
            current_points = points[current_indices]
            
            # Normalize
            current_points_centered = current_points - current_points.mean(axis=0)
            
            # Prepare tensor
            input_tensor = torch.from_numpy(current_points_centered.T).unsqueeze(0).to(device) # [1, 3, N]
            
            # Predict
            output = model(input_tensor) # [1, 7, N]
            output_probs = torch.softmax(output, dim=1).cpu().numpy()[0].T # [N, 7]
            
            # Accumulate
            # We add probabilities to the original points
            
            # Vectorized add
            np.add.at(probs, current_indices, output_probs)
            np.add.at(counts, current_indices, 1)

    # Average predictions
    # Avoid division by zero
    mask_valid = counts > 0
    probs[mask_valid] /= counts[mask_valid, None]
    
    # Get final labels
    preds = np.argmax(probs, axis=1)
    
    # Save results
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        
    output_filename = os.path.basename(args.test_file).replace('.ply', '_pred.ply')
    output_path = os.path.join(args.output_dir, output_filename)
    
    print(f"Saving predictions to {output_path}...")
    
    # Create new PlyData with label property
    # We copy input vertex elements and add 'label' or 'class'
    vertex_data = plydata['vertex'].data
    
    # Update or add 'label'
    # It's tricky to modify structured numpy array if dtype changes (adding field)
    # Easiest is to write a simple ASCII or binary PLY with x,y,z,label
    
    # Create structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('label', 'u1')]
    new_data = np.empty(len(points), dtype=dtype)
    new_data['x'] = points[:, 0]
    new_data['y'] = points[:, 1]
    new_data['z'] = points[:, 2]
    new_data['label'] = preds.astype(np.uint8)
    
    el = PlyElement.describe(new_data, 'vertex')
    PlyData([el], text=False).write(output_path)
    
    print("Done!")

if __name__ == '__main__':
    main()
