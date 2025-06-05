import albumentations as A
from albumentations.pytorch import ToTensorV2

class BaseVal2:
    def __init__(
            self,
            config,
            mean = (0.485, 0.456, 0.406),
            std = (0.229, 0.224, 0.225)
            ):
        self.config = config
        self.transform = A.Compose(
            [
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
                ], p=0.3),
                A.Resize(self.config.resize, self.config.resize),
                A.Normalize(mean=mean, std=std),
                ToTensorV2()
            ]
        )

    def __call__(self, image):
        return self.transform(image=image)["image"]