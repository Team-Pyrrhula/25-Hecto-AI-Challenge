# torchvision
import torchvision.transforms as transforms


def my_aug_v1(img_h, img_w, n_channels, norm_mean, norm_std):
    return transforms.Compose([
        transforms.Resize((img_h, img_w)),
        transforms.Grayscale(num_output_channels=n_channels),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm_mean, std=norm_std)
    ])

def my_aug_v2(img_h, img_w, p, norm_mean, norm_std):
    return transforms.Compose([
        transforms.Resize((img_h, img_w)),
        transforms.RandomHorizontalFlip(p),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm_mean, std=norm_std)
    ])