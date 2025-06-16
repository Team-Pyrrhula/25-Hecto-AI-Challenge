from transformers import AutoImageProcessor


class ConvNextV2Transforms:
    def __init__(self, model_name, **kwargs):
        self.transforms = AutoImageProcessor.from_pretrained(
            model_name, **kwargs
            )

    def train_aug(self, ):
        return self.transforms

    def validation_aug(self, ):
        return self.transforms

    def test_aug(self, ):
        return self.transforms
    