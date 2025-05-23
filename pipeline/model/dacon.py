import torch.nn as nn
import torchvision.models as models


# TODO: backbone / MLP classifier로 분리
class BaseModel(nn.Module):
    """데이콘 기본 제공 모델"""
    def __init__(self, num_classes):
        super(BaseModel, self).__init__()

        self.backbone = models.resnet18(weights='ResNet18_Weights.DEFAULT')
        self.feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.head = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        return x