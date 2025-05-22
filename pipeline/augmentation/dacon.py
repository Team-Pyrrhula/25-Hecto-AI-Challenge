# torchvision
import torchvision.transforms as transforms


def resize_and_normalize(img_h: int, img_w: int, \
                         norm_mean: list, norm_std: list) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_h, img_w)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=norm_mean,
            std=norm_std
        )
    ])
