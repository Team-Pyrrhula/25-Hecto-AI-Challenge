import sys
import types
import importlib


def load_module(step_name: str, module_name: str) -> types.ModuleType:
    """모듈을 불러오는 함수입니다.

    Args:
        step_name (str): pipeline의 단계명 ex) augmentation, dataset, dataloader, ...
        module_name (str): 특정 단계 내부에 구현한 모듈명

    Returns:
        types.ModuleType: 모듈 객체
    """
    try:
        return importlib.import_module(f'pipeline.{step_name}.{module_name}')
    except ModuleNotFoundError:
        sys.exit(f"{module_name}은 존재하지 않는 모듈입니다. 파이프라인을 종료합니다.")
        return
    except:
        sys.exit(f"예상치 못한 에러가 발생했습니다. 파이프라인을 종료합니다.")
        return
    