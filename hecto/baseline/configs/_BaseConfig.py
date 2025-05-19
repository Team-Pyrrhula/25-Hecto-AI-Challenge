import os
import torch
import yaml
from datetime import datetime

class BaseConfig:
    def __init__(self, 
                base_path:str = "./",
                data_path:str = "../data",
                save_path:str = "../save",
                train_csv:str = "train.csv",
                test_csv:str = "test.csv",
                seed:int = 42,
                ):
        # base info
        self.base_path = base_path
        self.data_path = os.path.join(base_path, data_path)
        self.save_path = save_path

        self.train_csv = os.path.join(self.data_path, train_csv)
        self.test_csv = os.path.join(self.data_path, test_csv)

        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.now = datetime.now()
        self.time = self.now.strftime("%Y_%m_%d_%H_%M")

    def __config2dict__(self):
        """_summary_
        Class to Dict dtype
        Returns:
            dict : transform dict by Class value
        """
        return {key: value for key, value in self.__dict__.items()}

    def config2yaml(self, mode='train'):
        """_summary_
        Class to YAML file
        Args:
            yaml_path (str, optional): path that want save yaml file (default= "config.yaml").
        """
        save_path = os.path.join(self.save_path, self.time)
        os.makedirs(save_path, exist_ok=True)

        save_name = os.path.join(save_path, f"{mode}_config.yaml")
        with open(save_name, "w") as file:
            yaml.dump(self.__config2dict__(), file)

    def yaml2config(self, yaml_file: str):
        """_summary_
        Load from YAML file
        Args:
            yaml_file (str): path of yaml file
        """
        with open(yaml_file, "r") as file:
            config = yaml.safe_load(file)
        
        for key, value in config.items():
            if hasattr(self, key):
                setattr(self, key, value)
        
        # post-processing if needed (e.g., resetting device)
        self.__post_init__()

    def __post_init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def print_config(self):
        print("="*50)
        for idx, (key, value) in enumerate(self.__dict__.items()):
            print(f"✅ {key} : {value}")
        print("="*50)