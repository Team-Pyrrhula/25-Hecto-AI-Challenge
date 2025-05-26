import yaml


def load_cfg(cfg_path: str) -> dict:
    """
    실험 설정에 사용할 설정 파일을 불러옵니다.

    Args:
        cfg_path: 설정 파일의 경로

    Return:
        dict: 설정 데이터
    """
    with open(cfg_path, encoding='utf-8') as f:
        cfg_dict = yaml.safe_load(f)
    
    return cfg_dict


def split_cfg(cfg: dict) -> tuple:
    """설정 파일을 분리해서 반환합니다.

    Args:
        cfg (dict): 설정 데이터

    Returns:
        tuple: (name, flow, run, log, save, etc)
    """
    # return (
    #     cfg['augmentation'], cfg['dataset'], cfg['dataloader'], cfg['model'],
    #     cfg['loss'], cfg['optim'], cfg['train'], cfg['validation'], cfg['inference'],
    #     cfg['metric'], cfg['scheduler'], cfg['log'], cfg['save'], cfg['etc']
    # )
    return (
        cfg['name'], cfg['flow'], cfg['run'], 
        cfg['log'], cfg['save'], cfg['etc']
    )