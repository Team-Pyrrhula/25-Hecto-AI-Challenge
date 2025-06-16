import albumentations as A
import cv2


class ConvNextTransforms:
    """timm/convnext_ transforms convert to albumentation version
    """
    def __init__(self, *args, **kwargs):
        pass

    def train_aug(self, ):
        return A.Compose([
            A.RandomResizedCrop(size=(224, 224), scale=(0.08, 1.0), ratio=(0.75, 1.3333), interpolation=cv2.INTER_CUBIC),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=(0.6, 1.4), contrast=(0.6, 1.4), saturation=(0.6, 1.4), hue=(0., 0.), p=1.0),
            A.Normalize(mean=[0.4850, 0.4560, 0.4060], std=[0.2290, 0.2240, 0.2250]),
            A.ToTensorV2(),
        ])

    def validation_aug(self, ):
        return A.Compose([
            A.Resize(height=256, width=256, interpolation=cv2.INTER_CUBIC),
            A.CenterCrop(224, 224),
            A.Normalize(mean=[0.4850, 0.4560, 0.4060], std=[0.2290, 0.2240, 0.2250]),
            A.ToTensorV2(),
        ])

    def test_aug(self, ):
        return A.Compose([
            A.Resize(height=256, width=256, interpolation=cv2.INTER_CUBIC),
            A.CenterCrop(224, 224),
            A.Normalize(mean=[0.4850, 0.4560, 0.4060], std=[0.2290, 0.2240, 0.2250]),
            A.ToTensorV2(),
        ])