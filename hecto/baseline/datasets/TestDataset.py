from torch.utils.data import Dataset
import transforms
import cv2
import os

class TestDataset(Dataset):
    def __init__(self,
                 test_confing=None,
                 df=None,
                 ):
        
        self.confing = test_confing
        self.df = df

        self.image = self.df['images'].values

        self.transform = getattr(transforms, self.confing.transform, None)
        if self.transform is not None:
            self.transform = self.transform(self.confing)


    def __len__(self):
        return (len(self.df))
    
    def __getitem__(self, index):
        img = cv2.imread(os.path.join(self.config.data_path, self.images[index]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            img = self.transform(img)
        return {
            'image' : img
        }
