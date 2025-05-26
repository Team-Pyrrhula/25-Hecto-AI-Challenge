import torch.nn as nn
import timm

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

        self.classifier = nn.Linear(self.feature_dim, config.class_num)

    def forward(self, x):
        feat = self.encoder(x)              # [B, D]
        class_logits = self.classifier(feat)  # [B, class_num]
        return class_logits