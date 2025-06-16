import torch.nn as nn
from transformers import AutoModelForImageClassification, ViTForImageClassification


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
    

class GoogleViT(nn.Module):
    def __init__(self, model_name):
        super(GoogleViT, self).__init__()
        model = ViTForImageClassification.from_pretrained(model_name)

        # set embedding_dim
        self.embedding_dim = model.classifier.in_features

        # set backbone
        self.backbone = model.vit

    def forward(self, x):
        return self.backbone(x).last_hidden_state[:, 0, :]