import torch.nn as nn
import timm


class TResNet(nn.Module):
    def __init__(self, model_name, pretrained, num_classes):
        super(TResNet, self).__init__()

        self.model = timm.create_model(
            model_name, pretrained
        )

        self.feature_dim = self.model.head.fc.in_features
        self.model.head.fc = nn.Linear(
            self.feature_dim, num_classes, bias=True
        )

    def forward(self, x):
        return self.model(x)