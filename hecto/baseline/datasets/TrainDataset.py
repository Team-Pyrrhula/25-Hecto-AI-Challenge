from torch.utils.data import Dataset
from PIL import Image
import transforms
import os
import numpy as np
import random

class TrainDataset(Dataset):
    def __init__(self,
                 train_config=None,
                 mode='train',
                 df=None,
                 ):
        
        self.config = train_config
        self.df = df
        
        self.images = self.df['img_path'].values
        self.labels = self.df['label'].values

        if mode == 'train':
            if self.config.cutmix or self.config.mixup:
                self.transform = getattr(transforms, "BaseTrain", None)
            else:
                self.transform = getattr(transforms, self.config.transform, None)
        elif mode == 'val':
            self.transform = getattr(transforms, self.config.val_transform, None)

        if self.transform is not None:
            self.transform = self.transform(self.config)
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, index):
        img_path = os.path.join(self.config.data_path, self.images[index])
        img = np.array(Image.open(img_path).convert('RGB'))

        if self.transform is not None:
            img = self.transform(img)

        return {
            'image' : img,
            'label' : self.labels[index]
        }