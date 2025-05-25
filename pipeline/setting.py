# external library
from torch.utils.data import Subset, DataLoader

# custom modules
from pipeline.utils.module import load_module
from pipeline.utils.object import load_object


def print_setting_info(func):
    def wrapper():
        print(f">> {func.__name__} << in progress...")
        func()
        print(f"Finish {func.__name__}")
        print('-~' * 20)

    return wrapper


@print_setting_info
def set_augmentation(cfg: dict):
    """augmentation 설정
    """
    aug_obj = load_object(
        load_module(cfg['module_name']),
        cfg['cls_name'],
    )(**cfg['hparams'])

    print(f"using >> {aug_obj} <<")
    return aug_obj

@print_setting_info
def set_dataset(cfg: dict):
    """dataset 설정
    """
    dataset_obj = load_object(
        load_module(cfg['module_name']),
        cfg['cls_name']
    )

    print(f"using >> {dataset_obj} <<")
    return dataset_obj

@print_setting_info
def set_dataloader(cfg: dict):
    """dataloader 설정
    """
    return

@print_setting_info
def set_model(cfg: dict):
    """model 설정
    """
    return

@print_setting_info
def set_loss_function(cfg: dict):
    """loss function 설정
    """
    return

@print_setting_info
def set_optimizer(cfg: dict):
    """optimizer 설정
    """
    return

@print_setting_info
def set_scheduler(cfg: dict):
    """scheduler 설정
    """
    return

@print_setting_info
def set_metric(cfg: dict):
    """metric 설정
    """
    return

