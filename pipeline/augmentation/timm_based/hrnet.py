import timm


class HRNetTransforms:
    def __init__(self, model_name, pretrained):
        self.data_config = timm.data.resolve_model_data_config(
            timm.create_model(model_name, pretrained)
        )

    def train_aug(self, ):
        return timm.data.create_transform(
            **self.data_config, is_training=True
            )

    def validation_aug(self, ):
        return timm.data.create_transform(
            **self.data_config, is_training=False
            )

    def test_aug(self, ):
        return timm.data.create_transform(
            **self.data_config, is_training=False
            )
    