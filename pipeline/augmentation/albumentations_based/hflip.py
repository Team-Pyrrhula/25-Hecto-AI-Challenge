import albumentations as A


class HFlipAndNormalize:
    def __init__(self, img_h, img_w, p, norm_mean, norm_std):
        self.img_h = img_h
        self.img_w = img_w
        self.p = p
        self.norm_mean = norm_mean
        self.norm_std = norm_std

    def train_aug(self, ):
        return A.Compose([
            A.Resize(self.img_h, self.img_w),
            A.HorizontalFlip(self.p),
            A.Normalize(mean=self.norm_mean, std=self.norm_std),
            A.ToTensorV2(),
            ])

    # no hflip
    def validation_aug(self, ):
        return A.Compose([
            A.Resize(self.img_h, self.img_w),
            A.Normalize(mean=self.norm_mean, std=self.norm_std),
            A.ToTensorV2(),
            ])

    # no hflip
    def test_aug(self, ):
        return A.Compose([
            A.Resize(self.img_h, self.img_w),
            A.Normalize(mean=self.norm_mean, std=self.norm_std),
            A.ToTensorV2(),
            ])
