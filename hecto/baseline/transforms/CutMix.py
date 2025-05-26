from typing import Tuple
import numpy as np
import torch

class CutMix:
    """CutMix 데이터 증강 기법"""
    
    def __init__(self, alpha: float = 1.0):
        """
        Args:
            alpha: 베타 분포 파라미터
            num_classes: 클래스 수
        """
        self.alpha = alpha
    
    def __call__(self, x: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Args:
            x: 입력 이미지 배치 (B, C, H, W)
            target: 타겟 레이블 (B,)
        
        Returns:
            mixed_x: CutMix가 적용된 이미지
            target_a, target_b: 원본 타겟들
            lam: 실제 혼합 비율
        """
        batch_size = x.size(0)
        
        # 람다 값 샘플링
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
        
        # 배치 내에서 랜덤하게 인덱스 섞기
        indices = torch.randperm(batch_size).to(x.device)
        
        # Cut 영역 결정
        _, _, H, W = x.shape
        cut_ratio = np.sqrt(1. - lam)
        cut_w = int(W * cut_ratio)
        cut_h = int(H * cut_ratio)
        
        # Cut 영역의 중심점 결정
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        # Cut 영역의 좌표 계산
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        # CutMix 적용
        mixed_x = x.clone()
        mixed_x[:, :, bby1:bby2, bbx1:bbx2] = x[indices, :, bby1:bby2, bbx1:bbx2]
        
        # 실제 섞인 비율 계산
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
        
        # 타겟 반환
        target_a = target
        target_b = target[indices]
        
        return mixed_x, target_a, target_b, lam