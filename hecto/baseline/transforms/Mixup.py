from typing import Tuple
import numpy as np
import torch

class Mixup:
    """Mixup 데이터 증강 기법"""
    
    def __init__(self, alpha: float = 1.0,):
        """
        Args:
            alpha: 베타 분포 파라미터
            num_classes: 클래스 수
        """
        self.alpha = alpha
    
    def __call__(self, x: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """
        Args:
            x: 입력 이미지 배치 (B, C, H, W)
            target: 타겟 레이블 (B,)
        
        Returns:
            mixed_x: 혼합된 이미지
            target_a, target_b: 원본 타겟들
            lam: 혼합 비율
        """
        batch_size = x.size(0)
        
        # 람다 값 샘플링
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
        
        # 배치 내에서 랜덤하게 인덱스 섞기
        indices = torch.randperm(batch_size).to(x.device)
        
        # Mixup 적용
        mixed_x = lam * x + (1 - lam) * x[indices]
        
        # 타겟 반환 (원본 타겟들과 람다 값)
        target_a = target
        target_b = target[indices]
        
        return mixed_x, target_a, target_b, lam
