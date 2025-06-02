import torch.nn as nn
import torch

class CenterLoss(nn.Module):
    def __init__(self, num_classes, feat_dim):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))
    
    def forward(self, features, labels):
        centers_batch = self.centers[labels]
        loss = ((features - centers_batch)**2).sum() / (2.0 * features.size(0))
        return loss