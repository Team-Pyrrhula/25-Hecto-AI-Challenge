from .BaseTrain import BaseTrain

import albumentations as A
from albumentations.pytorch import ToTensorV2

class StrongAug(BaseTrain):
    def __init__(
            self,
            config,
            mean=(0.45, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            aug_prob=0.7
            ):
        super().__init__(config, mean, std)
        self.aug_prob = aug_prob
        
        # 강한 증강 적용
        self.transform = A.Compose(
            [
                A.RandomResizedCrop(size=(self.config.resize, self.config.resize), scale=(0.6, 1.0)),
                A.HorizontalFlip(p=self.aug_prob),
                A.VerticalFlip(p=self.aug_prob * 0.3),
                A.RandomRotate90(p=self.aug_prob * 0.5),
                A.OneOf([
                    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
                    A.HueSaturationValue(hue_shift_limit=30, sat_shift_limit=50, val_shift_limit=40, p=1.0),
                    A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=1.0),
                ], p=self.aug_prob),
                A.OneOf([
                    A.GaussianBlur(blur_limit=(3, 9), p=1.0),
                    A.MotionBlur(blur_limit=(3, 9), p=1.0),
                    A.MedianBlur(blur_limit=7, p=1.0),
                ], p=self.aug_prob * 0.5),
                A.OneOf([
                    A.GaussNoise(p=1.0),
                    A.ISONoise(color_shift=(0.01, 0.1), intensity=(0.1, 0.5), p=1.0),
                    A.MultiplicativeNoise(multiplier=(0.9, 1.1), p=1.0),
                ], p=self.aug_prob * 0.4),
                A.Affine(scale=(0.8, 1.2), translate_percent=(-0.2, 0.2), rotate=(-30, 30), p=self.aug_prob),
                A.OneOf([
                    A.CoarseDropout(num_holes_range=(3, 6), hole_height_range=(0.1, 0.3), hole_width_range=(0.1, 0.3), fill_value=0, p=1.0),
                    A.GridDistortion(p=1.0),
                    A.ElasticTransform(p=1.0),
                ], p=self.aug_prob * 0.3),
                A.Normalize(mean=mean, std=std),
                ToTensorV2()
            ]
        )