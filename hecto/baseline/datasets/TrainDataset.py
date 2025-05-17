from torch.utils.data import Dataset
import transforms
import cv2
import os

class TrainDataset(Dataset):
    def __init__(self,
                 train_config=None,
                 mode='train',
                 df=None,
                 ):
        
        self.config = train_config
        self.df = df
        
        self.images = self.df['images'].values
        self.labels = self.df['labes'].values

        if mode == 'train':
            self.transform = getattr(transforms, self.config.transform, None)
        elif mode == 'val':
            self.transform = getattr(transforms, self.config.val_transform, None)

        if self.transform is not None:
            self.transform = self.transform(self.confing)
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, index):
        img = cv2.imread(os.path.join(self.config.data_path, self.images[index]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            img = self.transform(img)
        
        return {
            'image' : img,
            'label' : self.labels[index]
        }