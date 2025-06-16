import torch.nn as nn

# custom modules
from pipeline.utils.object import load_object_by_config


class ImgClfArchitecture(nn.Module):
    def __init__(self, backbone_cfg: dict, clf_cfg: dict, use_embedding=False):
        super(ImgClfArchitecture, self).__init__()
        self.use_embedding = use_embedding

        # backbone 생성
        self.backbone = load_object_by_config(backbone_cfg)(
            **backbone_cfg['name']['hparams']
        )

        # classifier 생성
        self.classifier = load_object_by_config(clf_cfg)(
            self.backbone.embedding_dim,
            **clf_cfg['name']['hparams']
        )

    def forward(self, x):
        embeddings = self.backbone(x)
        logits = self.classifier(embeddings)

        if self.use_embedding:
            return embeddings, logits
        else:
            return logits


class ImgClfArchitecture_SWP(nn.Module):
    def __init__(self, backbone_cfg: dict, clf_cfg: dict, use_embedding=False):
        super(ImgClfArchitecture_SWP, self).__init__()
        self.use_embedding = use_embedding

        # backbone 생성
        self.backbone = load_object_by_config(backbone_cfg)(
            do_pooling=False, **backbone_cfg['name']['hparams']
        )

        # swp 생성
        self.swp_block = load_object_by_config(
            backbone_cfg, obj_key='name2'
            )(embedding_dim=self.backbone.embedding_dim, **backbone_cfg['name2']['hparams'])

        # classifier 생성
        self.classifier = load_object_by_config(clf_cfg)(
            backbone_cfg['name2']['hparams']['hidden_size'],
            **clf_cfg['name']['hparams']
        )

    def forward(self, x):
        outs = self.backbone(x)
        embeddings = self.swp_block(outs)
        logits = self.classifier(embeddings)

        if self.use_embedding:
            return embeddings, logits
        else:
            return logits
