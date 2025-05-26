# built-in library
import argparse

# custom modules
from pipeline.utils.cfg import load_cfg
from pipeline.utils.module import load_module
from pipeline.utils.object import load_object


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
    cfg = load_cfg(args.cfg_path)['pipeline']

    # 파이프라인 이름 파싱
    pipe_name = args.cfg_path.split('/')[-1].split('.')[0]

    # 파이프라인 생성
    pipeline = load_object(
        load_module(cfg['name']['module']),
        cfg['name']['class']
    )(cfg, pipe_name)

    # # 파이프라인 생성
    # pipeline = CustomPipeline(
    #     cfg, args.cfg_path.split('/')[-1].split('.')[0]
    #     )

    # 파이프라인 실행
    pipeline.run()


if __name__ == "__main__":
    main()