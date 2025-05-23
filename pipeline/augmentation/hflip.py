# torchvision
import torchvision.transforms as transforms


class HFlipAndNormalize:
    def __init__(self, img_h, img_w, p, norm_mean, norm_std):
        self.img_h = img_h
        self.img_w = img_w
        self.p = p
        self.norm_mean = norm_mean
        self.norm_std = norm_std

    def train_aug(self, ):
        return transforms.Compose([
            transforms.Resize((self.img_h, self.img_w)),
            transforms.RandomHorizontalFlip(self.p),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.norm_mean, std=self.norm_std)
            ])

    # no hflip
    def validation_aug(self, ):
        return transforms.Compose([
            transforms.Resize((self.img_h, self.img_w)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.norm_mean, std=self.norm_std)
            ])

    # no hflip
    def test_aug(self, ):
        return transforms.Compose([
            transforms.Resize((self.img_h, self.img_w)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.norm_mean, std=self.norm_std)
            ])
