import torch.nn as nn
import timm


class ConvNext(nn.Module):
    def __init__(self, model_name, pretrained, do_pooling=True):
        super(ConvNext, self).__init__()
        self.do_pooling = do_pooling
        
        model = timm.create_model(
            model_name, pretrained
        )

        # set embedding_dim
        self.embedding_dim = model.head.fc.in_features

        # set pooling if necessary
        if self.do_pooling:
            self.pooling = model.head.global_pool

        # get backbone from model
        model.head = nn.Identity()
        self.backbone = model

    def forward(self, x):
        outs = self.backbone(x)

        if self.do_pooling:
            return self.pooling(outs)
        else:
            return outs