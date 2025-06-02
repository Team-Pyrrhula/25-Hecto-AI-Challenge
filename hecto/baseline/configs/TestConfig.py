from ._BaseConfig import BaseConfig
import pandas as pd

class TestConfig(BaseConfig):
    def __init__(self,
                base_path:str = "./",
                data_path:str = "../data",
                save_path:str = "../save",
                train_csv:str = "train.csv",
                test_csv:str = "test.csv",
                label_encoder_path:str = 'le.pkl',
                seed:int = 42,
                model:str = 'timm/tf_efficientnetv2_s.in21k',
                model_path:str = "base.pth",
                class_num:int = 396,
                deep_classifier:bool = False,
                centerloss:bool = False,
                resize:int = 224,
                transform:str = "BaseVal",
                batch_size:int = 256,
                logging_per:float = 0.3,
                num_workers:int = 2,
                ):
        super().__init__(base_path=base_path,
                         data_path=data_path,
                         save_path=save_path,
                         train_csv=train_csv,
                         test_csv=test_csv,
                         seed=seed)
        
        self.label_encoder_path = label_encoder_path
        
        self.deep_classifier = deep_classifier
        self.centerloss = centerloss

        # test setting
        self.model = model
        self.model_path = model_path
        self.class_num = class_num

        self.resize = resize
        self.transform = transform
        self.batch_size = batch_size
        self.logging_iter = int(len(pd.read_csv(self.test_csv)) // self.batch_size * logging_per)
        self.num_workers = num_workers