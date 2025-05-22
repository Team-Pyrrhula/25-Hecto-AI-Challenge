from .BaseTrain import BaseTrain

import albumentations as A
from albumentations.pytorch import ToTensorV2

class CutOut(BaseTrain):
    def __init__(
            self,
            config,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            ):
        super().__init__(config, mean, std)
        self.transform = A.Compose(
            [
                A.RandomResizedCrop(size=(self.config.resize, self.config.resize), scale=(0.8, 1.0)),
                A.Normalize(mean=mean, std=std),
                A.OneOf([
                    A.HorizontalFlip(),  # 좌우 반전
                    A.VerticalFlip(), # 상하 반전
                    A.NoOp(), # Nope
                ], p=1.0), 
                A.OneOf([
                    A.RandomBrightnessContrast(),
                    A.ColorJitter(),
                    A.GaussianBlur(),
                    A.MotionBlur(),
                    A.GaussNoise(),
                    A.ISONoise(),
                    A.NoOp(),
                ], p=1.0),
                A.CoarseDropout(
                    num_holes_range=(4, 8),  # 3~5개의 구멍 생성
                    hole_height_range=(20, 40),  # 높이 20~40픽셀
                    hole_width_range=(20, 40),   # 너비 20~40픽셀
                    fill=255,  # 하얀색으로 채우기
                    p=0.5  # 100% 적용
                ),
                ToTensorV2(),
            ]
        )