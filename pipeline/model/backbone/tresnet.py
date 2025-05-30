import torch.nn as nn
import timm


class TResNet(nn.Module):
    def __init__(self, model_name, pretrained):
        super(TResNet, self).__init__()
        model = timm.create_model(
            model_name, pretrained
        )

        # get backbone from model
        self.backbone = model.body

        # set embedding_dim
        self.embedding_dim = model.head.fc.in_features

        # set pooling if necessary
        self.pooling = model.head.global_pool

    def forward(self, x):
        return self.pooling(self.backbone(x))