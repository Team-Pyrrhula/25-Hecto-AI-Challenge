from .BaseTrain import BaseTrain

import albumentations as A
from albumentations.pytorch import ToTensorV2

class BaseAug2(BaseTrain):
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
                A.RandomResizedCrop(size=(self.config.resize, self.config.resize), scale=(0.9, 1.0)),
                A.HorizontalFlip(p=self.aug_prob),
                A.ColorJitter(
                    brightness=0.15,
                    contrast=0.15, 
                    saturation=0.15,
                    hue=0.0,
                    p=0.6
                ),
                A.OneOf([
                    A.Rotate(limit=5), 
                    A.Affine(translate_percent=(0.05, 0.05)),
                    A.NoOp(),
                ], p=1.0),
                A.OneOf([
                    A.GaussianBlur(blur_limit=(3, 7)),
                    A.MotionBlur(blur_limit=(3, 7)),
                    A.NoOp(),
                ], p=1.0),
                A.OneOf([
                    A.GaussNoise(),
                    A.ISONoise(),
                    A.NoOp(),
                ], p=1.0),
                A.Normalize(mean=mean, std=std),
                ToTensorV2()
            ]
        )