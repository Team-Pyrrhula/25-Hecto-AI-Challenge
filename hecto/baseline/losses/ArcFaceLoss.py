import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ArcFaceLoss(nn.Module):
    def __init__(self, in_features=1280, out_features=396, s=30.0, m=0.50):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s  # scale parameter
        self.m = m  # margin parameter
        
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        
    def forward(self, input, label):
        # ensure weight is on the same device as input
        weight = self.weight.to(input.device)
        
        # normalize features and weights
        input_norm = F.normalize(input, p=2, dim=1)
        weight_norm = F.normalize(weight, p=2, dim=1)
        
        # compute cosine similarity
        cosine = torch.mm(input_norm, weight_norm.t())
        
        # clamp cosine to avoid numerical issues
        cosine = torch.clamp(cosine, -1.0 + 1e-7, 1.0 - 1e-7)
        
        # compute sine
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2))
        
        # cos(theta + m)
        phi = cosine * math.cos(self.m) - sine * math.sin(self.m)
        
        # one-hot encoding
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)
        
        # calculate output with margin applied only to target class
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.s
        
        return F.cross_entropy(output, label)