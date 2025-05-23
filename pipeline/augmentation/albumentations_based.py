import albumentations as A


def my_aug_v3(max_size, p, norm_mean, norm_std):
    return A.Compose([
        A.LongestMaxSize(max_size=max_size),
        A.PadIfNeeded(min_height=max_size, min_width=max_size),
        A.HorizontalFlip(p=p),
        A.Normalize(mean=norm_mean, std=norm_std),
        A.ToTensorV2()
    ])