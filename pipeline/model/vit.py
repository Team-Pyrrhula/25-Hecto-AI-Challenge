import torch.nn as nn
from transformers import AutoModelForImageClassification


class VisionTransformer(nn.Module):
    def __init__(self, model_name, num_classes):
        super(VisionTransformer, self).__init__()

        self.backbone = AutoModelForImageClassification.from_pretrained(model_name)
        self.feature_dim = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Identity()
        self.head = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x):
        x = self.backbone(x).logits
        x = self.head(x)

        return x