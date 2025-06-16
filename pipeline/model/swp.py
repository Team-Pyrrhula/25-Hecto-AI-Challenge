"""
Reference:
    - paper: Deep CNNs With Spatially Weighted Pooling for Fine-Grained Car Recognition
    - code: https://github.com/duongttr/SWP-TF2
"""
import torch
import torch.nn as nn


class SWPLayer(nn.Module):
    def __init__(self, h=7, w=7, num_masks=9, stddev=0.005):
        super(SWPLayer, self).__init__()

        # Spatially Weighted Pooling Masks (K, H, W)
        self.masks = nn.Parameter(
            torch.empty((num_masks, h, w)),
            requires_grad=True)
        
        # init masks
        nn.init.normal_(self.masks, mean=0, std=stddev)

    def forward(self, x):
        return torch.einsum('bchw,mhw->bcm', x, self.masks)


class SWPBlock(nn.Module):
    def __init__(self, h=7, w=7, num_masks=9, stddev=0.005,
                 embedding_dim=2048, hidden_size=2048, dropout_ratio=0.5):
        super(SWPBlock, self).__init__()

        self.swp = nn.Sequential(
            SWPLayer(h, w, num_masks, stddev),
            nn.BatchNorm1d(embedding_dim),
            nn.Flatten(start_dim=1),
            nn.ReLU(),
        )

        self.fc = nn.Sequential(
            nn.Linear(embedding_dim * num_masks, hidden_size, bias=True),
            nn.BatchNorm1d(hidden_size),
            nn.Dropout(dropout_ratio),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.fc(self.swp(x))