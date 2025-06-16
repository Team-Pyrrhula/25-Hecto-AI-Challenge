import albumentations as A


light = A.Compose(
    [
        A.RandomBrightnessContrast(p=1),
        A.RandomGamma(p=1),
        A.CLAHE(p=1),
    ],
    p=1,
    strict=True,
    seed=137,
)

medium = A.Compose(
    [
        A.CLAHE(p=1),
        A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=50, val_shift_limit=50, p=1),
    ],
    p=1,
    strict=True,
    seed=137,
)


strong = A.Compose(
    [
        A.RGBShift(p=1),
        A.Blur(p=1),
        A.GaussNoise(p=1),
        A.ElasticTransform(p=1),
    ],
    p=1,
    strict=True,
    seed=137,
)