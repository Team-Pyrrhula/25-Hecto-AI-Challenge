from .BaseTrain import BaseTrain

import albumentations as A
from albumentations.pytorch import ToTensorV2

class FlipAug(BaseTrain):
    def __init__(
            self,
            config,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            aug_prob=0.5
            ):
        super().__init__(config, mean, std)
        self.aug_prob = aug_prob

        self.transform = A.Compose(
            [
                A.Resize(config.resize, config.resize),
                A.Normalize(mean=mean, std=std),
                A.HorizontalFlip(p=0.5),
                ToTensorV2(),
            ]
        )