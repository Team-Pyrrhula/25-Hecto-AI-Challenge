import torch.nn as nn
import timm

from .ArcMarginProduct import ArcMarginProduct


class BaseModel(nn.Module):
    def __init__(self,
                 config,
                 pretrain:bool=True,
                 ):
        super(BaseModel, self).__init__()
        self.config = config

        self.encoder = timm.create_model(
            config.model,
            pretrained=pretrain,
            num_classes=0  # We will define our own classifier head
        )

        self.feature_dim = self.encoder.num_features
        
        if self.config.deep_classifier:
            self.classifier = nn.Sequential(
                nn.Linear(self.feature_dim, 1000),
                nn.BatchNorm1d(1000),
                nn.Dropout(0.5),
                nn.Linear(1000, config.class_num)
            )
        elif self.config.arcface:
            self.classifier = ArcMarginProduct(
                in_features=self.feature_dim,
                out_features=self.config.class_num
            )
        else:
            self.classifier = nn.Linear(self.feature_dim, config.class_num)

    def forward(self, x):
        feat = self.encoder(x)              # [B, D]
        class_logits = self.classifier(feat)  # [B, class_num]
        return class_logits