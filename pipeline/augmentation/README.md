### Augmentation 추가 방법
1. `augmentation` 디렉토리 아래에 `.py` 파일 생성
1. 파일 내부에 다음과 같은 형태의 클래스 구현
    ```python
    class YourAugName:
        def __init__(self, args_what_you_need):
            pass

        def train_aug(self, ):
            return transforms.Compose([]) # or A.Compse([]) (albumentations)

        def validation_aug(self, ):
            return transforms.Compose([]) # or A.Compse([]) (albumentations)

        def test_aug(self, ):
            return transforms.Compose([]) # or A.Compse([]) (albumentations)
    ```
    - `train_aug`, `validation_aug`, `test_aug` method는 **항상 augmentation pipeline을 반환해야만 함**