import os
from PIL import Image
from torch.utils.data import Dataset



# TODO: CHECK!!!!!!!!!!!!!!!!!!!!!! 
class CustomImgDataset(Dataset):
    """데이콘에서 제공한 기본 데이터셋 클래스
    (transformers.AutoFeatureExtractor 호환)
    """
    def __init__(self, root_dir, transform=None, is_test=False):
        self.root_dir = root_dir
        self.transform = transform
        self.is_test = is_test
        self.samples = []

        if is_test:
            for fname in sorted(os.listdir(root_dir)):
                if fname.lower().endswith(('.jpg')):
                    img_path = os.path.join(root_dir, fname)
                    self.samples.append((img_path, ))
        else:
            self.classes = sorted(os.listdir(root_dir))
            self.class2idx = {
                cls_name: i for i, cls_name in enumerate(self.classes)
            }

            for cls_name in self.classes:
                cls_folder = os.path.join(root_dir, cls_name)
                for fname in os.listdir(cls_folder):
                    if fname.lower().endswith(('.jpg')):
                        img_path = os.path.join(cls_folder, fname)
                        label = self.class2idx[cls_name]
                        self.samples.append((img_path, label))

    def __len__(self, ):
        return len(self.samples)

    def __getitem__(self, idx):
        if self.is_test:
            img_path = self.samples[idx][0]
            img = Image.open(img_path).convert('RGB')
            if self.transform:
                img = self.transform(
                    images=img, return_tensors="pt"
                    )['pixel_values'].squeeze()
            return img
        else:
            img_path, label = self.samples[idx]
            img = Image.open(img_path).convert('RGB')
            if self.transform:
                img = self.transform(
                    images=img, return_tensors="pt"
                    )['pixel_values'].squeeze()
            return img, label