# built-in library
import sys
import types
from typing import Any

def load_object(module: types.ModuleType, obj_name: str) -> Any:
    """모듈로부터 객체(함수, 클래스 등)를 불러오는 함수입니다.

    Args:
        module (types.ModuleType): 모듈 객체 자체
        obj_name (str): 불러오려는 객체명

    Returns:
        Any: 객체
    """
    try:
        return getattr(module, obj_name)
    except AttributeError:
        sys.exit(f"{obj_name}은 존재하지 않는 객체입니다. 파이프라인을 종료합니다.")
        return
    except:
        sys.exit(f"예상치 못한 에러가 발생했습니다. 파이프라인을 종료합니다.")
        return