import sys
import types
import importlib


def load_module(module_name: str) -> types.ModuleType:
    """모듈을 불러오는 함수입니다.

    Args:
        module_name (str): 모듈 이름 
            ex1) 'pipeline.augmentation.torchvision_based.dacon'
            ex2) 'torch.nn'
                - 외부 라이브러리의 경우, 설치되어있어야만 불러올 수 있음

    Returns:
        types.ModuleType: 모듈 객체
    """
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError:
        sys.exit(f"{module_name}은 존재하지 않는 모듈입니다. 파이프라인을 종료합니다.")
        return
    except:
        sys.exit(f"예상치 못한 에러가 발생했습니다. 파이프라인을 종료합니다.")
        return
    