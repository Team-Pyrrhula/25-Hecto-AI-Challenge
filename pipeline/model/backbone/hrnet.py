import timm
import torch.nn as nn


class HRNet(nn.Module):
    def __init__(self, model_name, pretrained):
        super(HRNet, self).__init__()
        model = timm.create_model(
            model_name, pretrained
        )

        # set embedding_dim
        self.embedding_dim = model.classifier.in_features
        model.classifier = nn.Identity()

        # set pooling if necessary
        self.pooling = model.global_pool
        model.global_pool = nn.Identity()

        # set backbone
        model.head_drop = nn.Identity()
        self.backbone = model

    def forward(self, x):
        return self.pooling(self.backbone(x))

        