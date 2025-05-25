import torch
import torch.nn as nn
import torch.nn.functional as F

class NTXentLoss(nn.Module):
    def __init__(self, temperature=0.5):
        super(NTXentLoss, self).__init__()
        self.temperature = temperature

    def forward(self, z1, z2):
        """
        z1, z2: [batch_size, projection_dim]
        """
        batch_size = z1.size(0)

        # Normalize embeddings
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        # Concatenate
        representations = torch.cat([z1, z2], dim=0)  # [2*B, D]

        # Similarity matrix
        similarity_matrix = torch.matmul(representations, representations.T)
        sim_exp = torch.exp(similarity_matrix / self.temperature)

        # Mask self-similarity
        mask = (~torch.eye(2 * batch_size, dtype=torch.bool)).to(z1.device)
        sim_exp = sim_exp * mask

        # Positive similarity
        pos_sim = torch.exp(torch.sum(z1 * z2, dim=-1) / self.temperature)
        pos_sim = torch.cat([pos_sim, pos_sim], dim=0)

        # Denominator
        denom = sim_exp.sum(dim=1)

        loss = -torch.log(pos_sim / denom)
        return loss.mean()