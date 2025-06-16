from transformers import AutoFeatureExtractor
from transformers import ViTImageProcessor


class TheRealCyberLordVitTransforms:
    def  __init__(self, model_name):
        self.extractor = AutoFeatureExtractor.from_pretrained(model_name)

    def train_aug(self, ):
        return self.extractor

    def validation_aug(self, ):
        return self.extractor

    def test_aug(self, ):
        return self.extractor


# TODO: transformers의 processor는 test 기준!!
# training을 위한 augmentation이 추가로 필요
class GoogleVitTransforms:
    def __init__(self, model_name):
        self.processor = ViTImageProcessor.from_pretrained(model_name)

    def train_aug(self, ):
        return self.processor

    def validation_aug(self, ):
        return self.processor

    def test_aug(self, ):
        return self.processor
    