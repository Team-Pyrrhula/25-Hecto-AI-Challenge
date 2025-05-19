from torch.utils.data import Dataset
from PIL import Image
import transforms
import os
import numpy as np

class TestDataset(Dataset):
    def __init__(self,
                 test_config=None,
                 df=None,
                 ):
        
        self.config = test_config
        self.df = df

        self.images = self.df['img_path'].values

        self.transform = getattr(transforms, self.config.transform, None)
        if self.transform is not None:
            self.transform = self.transform(self.config)


    def __len__(self):
        return (len(self.df))
    
    def __getitem__(self, index):
        img_path = os.path.join(self.config.data_path, self.images[index])
        img = np.array(Image.open(img_path).convert('RGB'))

        if self.transform is not None:
            img = self.transform(img)
        return {
            'image' : img
        }
