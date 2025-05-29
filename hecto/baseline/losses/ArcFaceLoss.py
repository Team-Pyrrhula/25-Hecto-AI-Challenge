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
        # normalize features and weights
        cosine = F.linear(F.normalize(input), F.normalize(self.weight))
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2))
        
        # cos(theta + m)
        phi = cosine * math.cos(self.m) - sine * math.sin(self.m)
        
        # one-hot encoding - 수정된 부분
        one_hot = torch.zeros_like(cosine)  # cosine과 같은 device/dtype 사용
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)
        
        # calculate output
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.s
        
        return F.cross_entropy(output, label)