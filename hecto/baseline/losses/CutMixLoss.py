import torch
import torch.nn as nn

class CutMixLoss:
    """CutMix를 위한 손실 함수"""
    
    def __init__(self, criterion=None):
        if criterion is None:
            self.criterion = nn.CrossEntropyLoss()
        else:
            self.criterion = criterion
    
    def __call__(self, pred: torch.Tensor, target_a: torch.Tensor, target_b: torch.Tensor, lam: float) -> torch.Tensor:
        """
        Args:
            pred: 모델 예측값 (B, num_classes)
            target_a: 첫 번째 타겟 (B,)
            target_b: 두 번째 타겟 (B,)
            lam: 혼합 비율
        
        Returns:
            loss: 계산된 손실값
        """
        return lam * self.criterion(pred, target_a) + (1 - lam) * self.criterion(pred, target_b)