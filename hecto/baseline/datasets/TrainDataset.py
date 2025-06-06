from torch.utils.data import Dataset
from PIL import Image
import transforms
import os
import numpy as np
import random
from transforms import Mosaic


class TrainDataset(Dataset):
    def __init__(self,
                 train_config=None,
                 mode='train',
                 df=None,
                 mosaic_prob=0.3  # 30% 확률로 모자이크 적용
                 ):
        
        self.config = train_config
        self.df = df
        self.mosaic_prob = mosaic_prob
        
        self.images = self.df['img_path'].values
        self.labels = self.df['label'].values

        if mode == 'train':
            self.transform = getattr(transforms, self.config.transform, None)
        elif mode == 'val':
            self.transform = getattr(transforms, self.config.val_transform, None)

        if self.transform is not None:
            self.transform = self.transform(self.config)
        
        # 모자이크 생성기 초기화
        if (self.config.mosaic):
            mosaic_size = (self.config.resize // 2, self.config.resize // 2)
            mosaic_gap = 5
            self.mosaic = Mosaic(target_size=mosaic_size, gap=mosaic_gap, background_color='black')
        
        # 레이블별 인덱스 그룹핑 (모자이크 생성을 위해)
        self.label_groups = {}
        for idx, label in enumerate(self.labels):
            if label not in self.label_groups:
                self.label_groups[label] = []
            self.label_groups[label].append(idx)
    
    def __len__(self):
        return len(self.df)
    
    def _get_same_label_images(self, current_index, label):
        """같은 레이블의 다른 이미지들을 가져옵니다."""
        same_label_indices = [idx for idx in self.label_groups[label] if idx != current_index]
        
        # 현재 이미지 포함해서 4개 선택
        if len(same_label_indices) >= 3:
            selected_indices = [current_index] + random.sample(same_label_indices, 3)
        else:
            # 같은 레이블 이미지가 부족하면 중복 허용
            selected_indices = [current_index]
            while len(selected_indices) < 4:
                selected_indices.extend(random.choices(same_label_indices, k=min(3, 4-len(selected_indices))))
            selected_indices = selected_indices[:4]
        
        return selected_indices
    
    def __getitem__(self, index):
        current_label = self.labels[index]
        
        if self.config.mosaic and random.random() < self.mosaic_prob and len(self.label_groups[current_label]) >= 2:
            # 같은 레이블의 이미지 4개 선택
            mosaic_indices = self._get_same_label_images(index, current_label)
            
            # 4개 이미지 경로 준비
            mosaic_paths = []
            for idx in mosaic_indices:
                img_path = os.path.join(self.config.data_path, self.images[idx])
                mosaic_paths.append(img_path)
            
            # 모자이크 생성 (경로를 직접 전달)
            img = self.mosaic(mosaic_paths)
        else:
            # 일반적인 단일 이미지 로드
            img_path = os.path.join(self.config.data_path, self.images[index])
            img = np.array(Image.open(img_path).convert('RGB'))

        # 변환 적용
        if self.transform is not None:
            img = self.transform(img)

        return {
            'image': img,
            'label': current_label
        }