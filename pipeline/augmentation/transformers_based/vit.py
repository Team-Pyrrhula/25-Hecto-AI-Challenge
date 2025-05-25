from transformers import AutoFeatureExtractor


class VitFeatureExtractor:
    def  __init__(self, model_name):
        self.extractor = AutoFeatureExtractor.from_pretrained(model_name)

    def train_aug(self, ):
        return self.extractor

    def validation_aug(self, ):
        return self.extractor

    def test_aug(self, ):
        return self.extractor
        