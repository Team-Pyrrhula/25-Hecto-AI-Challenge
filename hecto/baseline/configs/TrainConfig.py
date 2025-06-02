from ._BaseConfig import BaseConfig
import pandas as pd

class TrainConfig(BaseConfig):
    def __init__(self,
                base_path:str = "./",
                data_path:str = "../data",
                save_path:str = "../save",
                train_csv:str = "train.csv",
                test_csv:str = "test.csv",
                seed:int = 42,
                model:str = 'timm/tf_efficientnetv2_s.in21k',
                class_num:int = 396,
                deep_classifier:bool = False,
                centerloss:bool = False,
                epochs:int = 50,
                lr:float = 0.0001,
                resize:int = 224,
                val_per:float = 0.2,
                train_transform:str = "BaseTrain",
                val_transform:str = "BaseVal",
                batch_size:int = 32,
                val_batch_size:int = 128,
                logging_per:float = 0.3,
                num_workers:int = 2,
                criterion:str = "CrossEntropyLoss",
                optimizer:str = 'Adam',
                scheduler:str = 'StepLR',
                weight_sampler:bool = False,
                wandb:bool = False,
                cutmix:bool = False,
                mixup:bool = False,
                ):
        super().__init__(base_path=base_path,
                         data_path=data_path,
                         save_path=save_path,
                         train_csv=train_csv,
                         test_csv=test_csv,
                         seed=seed)
        
        # train setting
        self.model = model
        self.class_num = class_num
        self.centerloss = centerloss
        
        self.deep_classifier = deep_classifier
        self.epochs = epochs
        self.lr = lr
        self.resize = resize
        self.transform = train_transform
        self.val_transform = val_transform
        self.val_per = val_per
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size
        self.logging_iter = int(len(pd.read_csv(self.train_csv)) * (1 - val_per) // self.batch_size * logging_per)
        self.val_logging_iter = int(len(pd.read_csv(self.train_csv)) * (val_per) // self.batch_size * logging_per)
        self.num_workers = num_workers

        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scheduler_step_size = 5
        self.scheduler_gamma = 0.1
        self.scheduler_T_0 = 10
        self.scheduler_T_mult = 1
        self.scheduler_T_max = 50
        self.scheduler_eta_min = 1e-6

        self.mixup = mixup
        self.cutmix = cutmix

        self.weight_sampler = weight_sampler

        self.wandb = wandb

