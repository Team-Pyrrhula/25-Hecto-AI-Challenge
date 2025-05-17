import torch.nn as nn
import torch
import timm

class BaseModel(nn.Module):
    def __init__(self,
                 config,
                 pretrain:bool=True,
                 ):
        super(BaseModel, self).__init__()
        
        self.model= timm.create_model(
            config.model, pretrain, num_classes=config.class_num
        )

    def forward(self, x):
        return self.model(x)