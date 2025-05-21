# built-in library
import os
from tqdm import tqdm

# external library
from sklearn.model_selection import train_test_split

from torch.utils.data import DataLoader, Subset
from torch import nn, optim

# custom modules
from pipeline.utils.cfg import split_cfg
from pipeline.utils.module import load_module
from pipeline.utils.object import load_object
from pipeline.utils.device import get_udevice


# TODO: 실험명 설정, wandb logging, 코드 다듬기 등
class CustomPipeline:
    def __init__(self, cfg: dict):
        data_cfg, aug_cfg, dataset_cfg, dataloader_cfg, \
            model_cfg, loss_cfg, optim_cfg, self.etc_cfg = split_cfg(cfg)
        self.device = get_udevice()
        
        print('pipeline을 생성합니다...')
        
        # step 0: augmentation 정의
        print("[Step 0] augmentation 방식을 정의합니다...")
        augmentation = load_object(
            load_module('augmentation', aug_cfg['module_name']),
            aug_cfg['function_name'],
        )()
        print(f">> current augmentation: {aug_cfg['function_name']}")

        # step 1: dataset 정의
        # TODO: 수정(해야할수도)
        print("[Step 1] dataset을 정의합니다...")
        tr_data_path = os.path.join(data_cfg['root_dir'], data_cfg['tr_dir'])
        dataset = load_object(
            load_module('dataset', dataset_cfg['module_name']),
            dataset_cfg['cls_name'],
        )

        full_dataset = dataset(tr_data_path, None)
        targets = [label for _, label in full_dataset.samples]
        cls_names = full_dataset.classes

        tr_idx, val_idx = train_test_split(
            range(len(targets)), test_size=dataset_cfg['val_ratio'], stratify=targets, random_state=self.etc_cfg['seed'], 
        )

        tr_dataset = Subset(dataset(tr_data_path, augmentation), tr_idx)
        val_dataset = Subset(dataset(tr_data_path, augmentation), val_idx)

        print(f">> current dataset: {dataset_cfg['cls_name']}")
        print(f">> count of train/val imgs: {len(tr_idx)}/{len(val_idx)}")

        # step 2. dataloader 정의
        # TODO: custom dataloader가 필요한 경우 수정 (e.g., batch sampler 사용 등)
        print("[Step 2] dataloader를 정의합니다...")
        self.tr_loader = DataLoader(
            tr_dataset, dataloader_cfg['batch_size'], shuffle=True,
            )
        self.val_loader = DataLoader(
            val_dataset, dataloader_cfg['batch_size'], shuffle=False,
        )
        print(f">> current dataloader: default dataloader")

        # step 3. model 정의
        print("[Step 3] model을 정의합니다...")
        self.model = load_object(
            load_module('model', model_cfg['module_name']),
            model_cfg['cls_name']
        )(len(cls_names)).to(self.device)
        print(f">> current model: {model_cfg['cls_name']}")

        # step 4. loss function 정의
        print("[Step 4] loss function을 정의합니다...")
        self.criterion = load_object(nn, loss_cfg['name'])()
        print(f">> current loss function: {loss_cfg['name']}")

        # step 5. optimizer 정의
        print("[Step 5] optimizer를 정의합니다...")
        self.optimizer = load_object(optim, optim_cfg['name'])(
            self.model.parameters(), lr=float(optim_cfg['lr'])
        )
        print(f">> current optimizer: {optim_cfg['name']}")

    def train(self, epoch):
        self.model.train()
        tr_loss = 0.0
        for imgs, labels in tqdm(self.tr_loader, desc=f"[Epoch {epoch+1}/{self.etc_cfg['epochs']}] Training"):
            self.optimizer.zero_grad()

            imgs, labels = imgs.to(self.device), labels.to(self.device)
            outputs = self.model(imgs)
            loss = self.criterion(outputs, labels)

            loss.backward()
            self.optimizer.step()

            tr_loss += loss.item()

            # TODO: wandb logging
        
        avg_tr_loss = tr_loss / len(self.tr_loader)

    def validation(self, epoch):
        pass

    def inference(self, ):
        pass

    def run(self, ):
        """파이프라인 실행 함수"""
        best_logloss = float('inf')

        for epoch in range(self.etc_cfg['epochs']):
            self.train(epoch+1)
            self.validation(epoch+1)
            break