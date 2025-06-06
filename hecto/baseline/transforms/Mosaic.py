from typing import Tuple, List
import numpy as np
from PIL import Image

class Mosaic:
    def __init__(self, target_size: Tuple = (224, 224), gap: int = 10, background_color: str = 'white'):
        self.target_size = target_size
        self.gap = gap
        self.background_color = background_color
    
    def __call__(self, image_paths: List[str]) -> np.ndarray:
        """
        4개의 이미지 경로를 받아 2x2 격자로 배치하여 모자이크 이미지를 생성합니다.
        
        Args:
            image_paths: 4개의 이미지 파일 경로 리스트
            
        Returns:
            np.ndarray: 모자이크로 합쳐진 이미지 배열
        """
        if len(image_paths) != 4:
            raise ValueError("정확히 4개의 이미지 경로가 필요합니다.")
        
        # 이미지 경로에서 이미지를 로드하고 리사이즈
        processed_images = []
        for img_path in image_paths:
            # 이미지 파일 로드
            pil_img = Image.open(img_path).convert('RGB')
            
            # target_size로 리사이즈
            pil_img = pil_img.resize(self.target_size, Image.Resampling.LANCZOS)
            processed_images.append(pil_img)
        
        # 모자이크 이미지의 전체 크기 계산
        mosaic_width = self.target_size[0] * 2 + self.gap * 3  # 2개 이미지 + 3개 gap
        mosaic_height = self.target_size[1] * 2 + self.gap * 3  # 2개 이미지 + 3개 gap
        
        # 배경 이미지 생성
        if processed_images[0].mode == 'RGB':
            mosaic = Image.new('RGB', (mosaic_width, mosaic_height), self.background_color)
        else:
            mosaic = Image.new('RGBA', (mosaic_width, mosaic_height), self.background_color)
        
        # 이미지 배치 위치 계산 (2x2 격자)
        positions = [
            (self.gap, self.gap),  # 좌상단
            (self.gap * 2 + self.target_size[0], self.gap),  # 우상단
            (self.gap, self.gap * 2 + self.target_size[1]),  # 좌하단
            (self.gap * 2 + self.target_size[0], self.gap * 2 + self.target_size[1])  # 우하단
        ]
        
        # 각 이미지를 해당 위치에 붙여넣기
        for img, pos in zip(processed_images, positions):
            mosaic.paste(img, pos)
        
        # numpy array로 변환하여 반환
        return np.array(mosaic)