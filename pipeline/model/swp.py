"""
Reference:
    - paper: Deep CNNs With Spatially Weighted Pooling for Fine-Grained Car Recognition
    - code: https://github.com/duongttr/SWP-TF2
"""
import torch
import torch.nn as nn


class SWPLayer(nn.Module):
    def __init__(self, feature_dim, num_masks, stddev):
        super(SWPLayer, self).__init__()

        # Spatially Weighted Pooling Masks (K, H, W)
        self.masks = torch.empty((
            num_masks, feature_dim, feature_dim
            ), requires_grad=True)
        
        # init masks
        nn.init.normal_(self.masks, mean=0, std=stddev)

    def forward(self, embeddings):
        return torch.einsum(
            'bchw,mhw->bcm', embeddings, self.masks
            )