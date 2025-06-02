import torch.nn as nn
import timm

from .CenterLoss import CenterLoss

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

        if self.config.centerloss:
            self.centerloss = CenterLoss(
                num_classes=self.config.class_num,
                feat_dim=self.feature_dim
            )
        
        if self.config.deep_classifier:
            self.classifier = nn.Sequential(
                nn.Linear(self.feature_dim, 1000),
                nn.BatchNorm1d(1000),
                nn.Dropout(0.5),
                nn.Linear(1000, config.class_num)
            )
        else:
            self.classifier = nn.Linear(self.feature_dim, config.class_num)

    def forward(self, x, labels=None):
        feat = self.encoder(x)              # [B, D]
        class_logits = self.classifier(feat)  # [B, class_num]

        if self.config.centerloss and labels is not None:
            center_loss = self.centerloss(feat, labels)
            return (class_logits, center_loss)
        
        return class_logits