import torch


def get_udevice() -> torch.device:
    """학습 및 추론시 사용 가능한 장치를 찾아 반환합니다.

    Returns:
        torch.device: 'cuda' or 'cpu'
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    return device
        