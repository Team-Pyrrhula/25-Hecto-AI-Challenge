import albumentations as A
import cv2


class TResNetTransforms:
    """timm/tresnet_ transforms convert to albumentation version
    """
    def __init__(self, *args, **kwargs):
        pass

    def train_aug(self, ):
        return A.Compose([
            A.RandomResizedCrop(size=(224, 224), scale=(0.08, 1.0), ratio=(0.75, 1.3333), interpolation=cv2.INTER_LINEAR),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=(0.6, 1.4), contrast=(0.6, 1.4), saturation=(0.6, 1.4), hue=(0., 0.), p=1.0),
            A.Normalize(mean=[0., 0., 0.], std=[1., 1., 1.]),
            A.ToTensorV2(),
        ])

    def validation_aug(self, ):
        return A.Compose([
            A.Resize(height=256, width=256, interpolation=cv2.INTER_LINEAR),
            A.CenterCrop(224, 224),
            A.Normalize(mean=[0., 0., 0.], std=[1., 1., 1.]),
            A.ToTensorV2(),
        ])

    def test_aug(self, ):
        return A.Compose([
            A.Resize(height=256, width=256, interpolation=cv2.INTER_LINEAR),
            A.CenterCrop(224, 224),
            A.Normalize(mean=[0., 0., 0.], std=[1., 1., 1.]),
            A.ToTensorV2(),
        ])


class TResNetTransformsV2:
    """timm/tresnet_ transforms convert to albumentation version
    """
    def __init__(self, *args, **kwargs):
        pass

    def train_aug(self, ):
        return A.Compose([
            A.RandomResizedCrop(size=(224, 224), scale=(0.25, 1.0), ratio=(0.45, 2.2), interpolation=cv2.INTER_LINEAR),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=(0.6, 1.4), contrast=(0.6, 1.4), saturation=(0.6, 1.4), hue=(0., 0.), p=1.0),
            A.Normalize(mean=[0., 0., 0.], std=[1., 1., 1.]),
            A.ToTensorV2(),
        ])

    def validation_aug(self, ):
        return A.Compose([
            A.Resize(height=256, width=256, interpolation=cv2.INTER_LINEAR),
            A.CenterCrop(224, 224),
            A.Normalize(mean=[0., 0., 0.], std=[1., 1., 1.]),
            A.ToTensorV2(),
        ])

    def test_aug(self, ):
        return A.Compose([
            A.Resize(height=256, width=256, interpolation=cv2.INTER_LINEAR),
            A.CenterCrop(224, 224),
            A.Normalize(mean=[0., 0., 0.], std=[1., 1., 1.]),
            A.ToTensorV2(),
        ])
    

class TResNetTransformsV3:
    """timm/tresnet_ transforms convert to albumentation version
    """
    def __init__(self, *args, **kwargs):
        pass

    def train_aug(self, ):
        return A.Compose([
            A.OneOf([
                A.RandomResizedCrop(size=(448, 448), scale=(0.8, 1.0), ratio=(1.8, 2.2), interpolation=cv2.INTER_LINEAR),
                A.RandomResizedCrop(size=(448, 448), scale=(0.8, 1.0), ratio=(0.45, 0.55), interpolation=cv2.INTER_LINEAR),
                A.RandomResizedCrop(size=(448, 448), scale=(0.8, 1.0), ratio=(0.6, 1.6666), interpolation=cv2.INTER_LINEAR),
            ], p=1.0),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=(0.6, 1.4), contrast=(0.6, 1.4), saturation=(0.6, 1.4), hue=(0., 0.), p=1.0),
            A.Normalize(mean=[0., 0., 0.], std=[1., 1., 1.]),
            A.ToTensorV2(),
        ])

    def validation_aug(self, ):
        return A.Compose([
            A.Resize(height=512, width=512, interpolation=cv2.INTER_LINEAR),
            A.CenterCrop(448, 448),
            A.Normalize(mean=[0., 0., 0.], std=[1., 1., 1.]),
            A.ToTensorV2(),
        ])

    def test_aug(self, ):
        return A.Compose([
            A.Resize(height=512, width=512, interpolation=cv2.INTER_LINEAR),
            A.CenterCrop(448, 448),
            A.Normalize(mean=[0., 0., 0.], std=[1., 1., 1.]),
            A.ToTensorV2(),
        ])
