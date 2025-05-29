from torch.nn import (
    L1Loss,
    MSELoss,
    CrossEntropyLoss,
    CTCLoss,
    NLLLoss,
    PoissonNLLLoss,
    GaussianNLLLoss,
    KLDivLoss,
    BCELoss,
    BCEWithLogitsLoss,
    MarginRankingLoss,
    HingeEmbeddingLoss,
    MultiLabelMarginLoss,
    HuberLoss,
    SmoothL1Loss,
    SoftMarginLoss,
    MultiLabelSoftMarginLoss,
    CosineEmbeddingLoss,
    MultiMarginLoss,
    TripletMarginLoss,
    TripletMarginWithDistanceLoss,
)

from .FocalLoss import FocalLoss
from .OHEMLoss import OHEMLoss
from .OHEMFocalLoss import OHEMFocalLoss
from .NTXentLoss import NTXentLoss
from .MixupLoss import MixupLoss
from .CutMixLoss import CutMixLoss
from .ArcFaceLoss import ArcFaceLoss