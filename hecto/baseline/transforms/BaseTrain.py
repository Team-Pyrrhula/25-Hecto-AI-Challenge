import albumentations as A
from albumentations.pytorch import ToTensorV2

class BaseTrain:
    def __init__(
            self,
            config,
            mean = (0.485, 0.456, 0.406),
            std = (0.229, 0.224, 0.225)
            ):
        self.config = config
        self.transform = A.Compose(
            [
                A.Resize(self.config.resize, self.config.resize),
                A.Normalize(mean=mean, std=std),
                ToTensorV2()
            ]
        )

    def __call__(self, image):
        return self.transform(image=image)["image"]