import torch
import torch.nn as nn
import torch.nn.functional as F

class LocalFeatureAggregation(nn.Module):
    def __init__(self, d_in, d_out, k=16):
        super().__init__()
        self.k = k
        # Spatial Position Encoding MLP
        self.mlp1 = nn.Sequential(nn.Conv2d(10, d_out//2, 1), nn.BatchNorm2d(d_out//2), nn.ReLU())
        # Attentive Pooling MLP
        self.mlp2 = nn.Sequential(nn.Conv2d(d_in + d_out//2, d_out, 1), nn.BatchNorm2d(d_out), nn.ReLU())
        self.attention = nn.Sequential(nn.Conv2d(d_out, d_out, 1), nn.BatchNorm2d(d_out), nn.ReLU(), nn.Conv2d(d_out, 1, 1))

    def forward(self, xyz, feature):
        # xyz: [B, 3, N], feature: [B, d_in, N]
        B, _, N = xyz.shape
        
        # 1. Simple KNN (Calculate distance matrix)
        with torch.no_grad():
            dist = torch.cdist(xyz.transpose(1, 2), xyz.transpose(1, 2))  # [B, N, N]
            knn_idx = dist.topk(self.k, dim=-1, largest=False)[1]         # [B, N, K]
        
        # 2. Spatial Position Encoding (LocSE)
        # Get neighbor coordinates
        idx_base = torch.arange(0, B, device=xyz.device).view(-1, 1, 1) * N
        knn_idx_flat = (knn_idx + idx_base).view(-1)
        neighbor_xyz = xyz.transpose(1, 2).contiguous().view(B*N, 3)[knn_idx_flat].view(B, N, self.k, 3) # [B, N, K, 3]
        
        # Calculate relative position
        center_xyz = xyz.transpose(1, 2).unsqueeze(2).expand_as(neighbor_xyz)
        relative_xyz = neighbor_xyz - center_xyz
        relative_dist = torch.norm(relative_xyz, dim=-1, keepdim=True)
        
        # Concatenate spatial info [B, N, K, 10] -> [B, 10, N, K]
        spatial_info = torch.cat([center_xyz, neighbor_xyz, relative_xyz, relative_dist], dim=-1).permute(0, 3, 1, 2)
        spatial_feat = self.mlp1(spatial_info) # [B, d_out//2, N, K]
        
        # 3. Feature Aggregation
        # Get neighbor features
        if feature is not None:
            neighbor_feat = feature.transpose(1, 2).contiguous().view(B*N, -1)[knn_idx_flat].view(B, N, self.k, -1).permute(0, 3, 1, 2)
            aug_feat = torch.cat([neighbor_feat, spatial_feat], dim=1)
        else:
            aug_feat = spatial_feat
            
        aug_feat = self.mlp2(aug_feat) # [B, d_out, N, K]
        
        # 4. Attentive Pooling
        att_scores = F.softmax(self.attention(aug_feat), dim=-1) # [B, 1, N, K]
        agg_feat = torch.sum(aug_feat * att_scores, dim=-1)      # [B, d_out, N]
        
        return agg_feat

class RandLANetSeg(nn.Module):
    """
    RandLA-Net variant
    """
    def __init__(self, num_classes=7):
        super().__init__()
        # Extract basic features
        self.fc0 = nn.Conv1d(3, 8, 1)
        # Two consecutive LFA blocks (like receptive field expansion)
        self.lfa1 = LocalFeatureAggregation(d_in=8, d_out=64, k=16)
        self.lfa2 = LocalFeatureAggregation(d_in=64, d_out=128, k=16)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Conv1d(128, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Conv1d(64, num_classes, 1)
        )

    def forward(self, xyz):
        # xyz: [B, 3, N]
        feat = self.fc0(xyz)
        feat = self.lfa1(xyz, feat)
        feat = self.lfa2(xyz, feat)
        out = self.classifier(feat)
        return out

class PointNetSeg(nn.Module):
    def __init__(self, num_classes=7):
        super(PointNetSeg, self).__init__()
        # Local feature extraction
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        
        # Classification head after concatenating global and local features
        self.conv4 = nn.Conv1d(1088, 512, 1)
        self.conv5 = nn.Conv1d(512, 256, 1)
        self.conv6 = nn.Conv1d(256, num_classes, 1)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        n_pts = x.size(2)
        # Extract point features
        x = F.relu(self.bn1(self.conv1(x)))
        pointfeat = x
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        # Extract global features
        global_feat = torch.max(x, 2, keepdim=True)[0]
        global_feat = global_feat.view(-1, 1024, 1).repeat(1, 1, n_pts)
        
        # Concatenate global and local features
        x = torch.cat([pointfeat, global_feat], 1)
        
        # Point-wise classification
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        x = self.conv6(x)
        return x
