from .BaseTrain import BaseTrain

import albumentations as A
from albumentations.pytorch import ToTensorV2

"""
- Crop 비율 증가
- CutOut 추가
"""

class BaseAug4(BaseTrain):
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
                # Crop
                A.OneOf([
                    A.RandomResizedCrop(
                        size=(self.config.resize, self.config.resize),
                        scale=(0.8, 1.0),
                        ratio=(1.8, 2.2), # 세로 절반
                    ),
                    A.RandomResizedCrop(
                        size=(self.config.resize, self.config.resize),
                        scale=(0.8, 1.0),
                        ratio=(0.45, 0.55),  # 가로 절반 비율
                    ),
                    A.RandomResizedCrop(
                        size=(self.config.resize, self.config.resize),
                        scale=(0.25, 1.0),
                    ),
                ]),
                A.Resize(self.config.resize, self.config.resize),
                # Filp
                A.HorizontalFlip(p=self.aug_prob),
                A.OneOf([
                    A.RandomBrightnessContrast(p=1.0),
                    A.ColorJitter(p=1.0),
                ], p=self.aug_prob),
                A.OneOf([
                    A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                    A.MotionBlur(blur_limit=(3, 7), p=1.0),
                ], p=self.aug_prob * 0.5),
                A.OneOf([
                    A.GaussNoise(p=1.0),
                    A.ISONoise(p=1.0),
                ], p=self.aug_prob * 0.3),
                A.Affine(scale=(0.9, 1.1), translate_percent=(-0.1, 0.1), rotate=(-15, 15), p=self.aug_prob),
                A.Normalize(mean=mean, std=std),
                ToTensorV2()
            ]
        )