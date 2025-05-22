# built-in library
import argparse

# custom modules
from pipeline.base import CustomPipeline

from pipeline.utils.cfg import load_cfg
from pipeline.utils.seed import seed_everything


### set argparser ###
parser = argparse.ArgumentParser(
    description="2025 Hecto AI Challenge"
)
parser.add_argument(
    '--cfg_path', type=str,
    default='./cfgs/dacon.yaml',
    help='실험 설정 파일의 경로입니다.'
)
args, _ = parser.parse_known_args()
### set argparser ###


def main():
    # 사용자가 정의한 설정 파일을 불러옴
    cfg = load_cfg(args.cfg_path)

    # 시드 설정
    seed_everything(cfg['etc']['seed'])

    # 파이프라인 생성
    pipeline = CustomPipeline(cfg, args.cfg_path.split('/')[-1])

    # 파이프라인 실행
    pipeline.run()


if __name__ == "__main__":
    main()