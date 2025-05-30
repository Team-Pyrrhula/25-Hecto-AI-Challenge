import os
import random

import numpy as np
import torch


def seed_everything(seed: int = 42):
    """실험 재현을 위해 시드를 설정하는 함수

    Args:
        seed (int, optional): 시드값. Defaults to 42.
    """
    random.seed(seed)
    os.environ['PYTHONASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"using seed >> {seed} <<")