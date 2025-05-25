import torch.nn as nn
import torch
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
        if config.multi_view:
            self.projector = nn.Sequential(
                nn.Linear(self.feature_dim, self.feature_dim),
                nn.ReLU(),
                nn.Linear(self.feature_dim, config.projection_dim)  # e.g., 128
            )

    def forward(self, x):
        # Multi-view mode
        if self.config.multi_view and isinstance(x, (list, tuple)):
            # x = [view1, view2, ...] → each [B, C, H, W]
            features = [self.encoder(v) for v in x]       # List of [B, D]
            projections = [self.projector(f) for f in features]  # List of [B, D_p]

            # classification은 첫 번째 view 기준
            class_logits = self.classifier(features[0])   # [B, class_num]

            return projections, class_logits

        # Single-view mode
        else:
            feat = self.encoder(x)              # [B, D]
            class_logits = self.classifier(feat)  # [B, class_num]
            return class_logits