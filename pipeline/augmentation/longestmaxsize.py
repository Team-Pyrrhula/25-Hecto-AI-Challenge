import cv2
import albumentations as A


class LongestMaxSize:
    def __init__(self, max_size, p, norm_mean, norm_std):
        self.max_size = max_size
        self.p = p
        self.norm_mean = norm_mean
        self.norm_std = norm_std

    def train_aug(self, ):
        return A.Compose([
            A.LongestMaxSize(self.max_size),
            A.PadIfNeeded(
                self.max_size, self.max_size,
                border_mode=cv2.BORDER_REPLICATE,
                ),
            A.HorizontalFlip(self.p),
            A.Normalize(self.norm_mean, self.norm_std),
            A.ToTensorV2()
            ])

    # no hflip
    def validation_aug(self, ):
        return A.Compose([
            A.LongestMaxSize(self.max_size),
            A.PadIfNeeded(
                self.max_size, self.max_size,
                border_mode=cv2.BORDER_REPLICATE,
                ),
            A.Normalize(self.norm_mean, self.norm_std),
            A.ToTensorV2()
            ])

    # no hflip
    def test_aug(self, ):
        return A.Compose([
            A.LongestMaxSize(self.max_size),
            A.PadIfNeeded(
                self.max_size, self.max_size,
                border_mode=cv2.BORDER_REPLICATE,
                ),
            A.Normalize(self.norm_mean, self.norm_std),
            A.ToTensorV2()
            ])