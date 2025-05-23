# torchvision
import torchvision.transforms as transforms


class GrayscaleAndNormalize:
    def __init__(self, img_h, img_w, n_channels, norm_mean, norm_std):
        self.img_h = img_h
        self.img_w = img_w
        self.n_channels = n_channels
        self.norm_mean = norm_mean
        self.norm_std = norm_std

    def train_aug(self, ):
        return transforms.Compose([
            transforms.Resize((self.img_h, self.img_w)),
            transforms.Grayscale(num_output_channels=self.n_channels),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.norm_mean, std=self.norm_std)
            ])

    def validation_aug(self, ):
        return transforms.Compose([
            transforms.Resize((self.img_h, self.img_w)),
            transforms.Grayscale(num_output_channels=self.n_channels),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.norm_mean, std=self.norm_std)
            ])

    def test_aug(self, ):
        return transforms.Compose([
            transforms.Resize((self.img_h, self.img_w)),
            transforms.Grayscale(num_output_channels=self.n_channels),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.norm_mean, std=self.norm_std)
            ])
