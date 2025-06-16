import torch.nn as nn
from transformers import ConvNextV2ForImageClassification


class ConvNextV2(nn.Module):
    def __init__(self, model_name, do_pooling=True):
        super(ConvNextV2, self).__init__()
        self.do_pooling = do_pooling
        
        model = ConvNextV2ForImageClassification.from_pretrained(model_name)

        # set embedding_dim
        self.embedding_dim = model.classifier.in_features

        # get backbone from model
        self.backbone = model.convnextv2

    def forward(self, x):
        outs = self.backbone(x)

        if self.do_pooling:
            return outs.pooler_output
        else:
            return outs.last_hidden_state