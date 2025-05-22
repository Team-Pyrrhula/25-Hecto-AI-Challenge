# built-in library
import os
from tqdm import tqdm
from datetime import datetime

# external library
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch import nn, optim

import numpy as np

import wandb

# custom modules
from pipeline.utils.cfg import split_cfg
from pipeline.utils.module import load_module
from pipeline.utils.object import load_object
from pipeline.utils.device import get_udevice


# TODO: 코드 다듬기 등
class CustomPipeline:
    def __init__(self, cfg: dict, pipe_name: str):
        self.aug_cfg, self.dataset_cfg, \
            self.dataloader_cfg, self.model_cfg, self.loss_cfg, \
                self.optim_cfg, self.etc_cfg = split_cfg(cfg)
        
        self.device = get_udevice()
        self.pipe_name = f'{datetime.now().strftime("%Y%m%d%H%M%S")}_{pipe_name}'

        # wandb init
        if self.etc_cfg['logging'] == True:
            self.wandb_run = wandb.init(
                entity='nstalways',
                project='25-Hecto-AI-Challenge',
                dir='../wandb',
                name=self.pipe_name,
                config=cfg,
            )
        
        print('Pipeline을 생성합니다...')
        
        # TODO: train/val 따로 적용할 경우 수정 필요
        ########## step 0: augmentation 정의 ##########
        print("[Step 0] Augmentation 방식을 정의합니다...")
        aug_obj = load_object(
            load_module('augmentation', self.aug_cfg['module_name']),
            self.aug_cfg['function_name'],
        )(**self.aug_cfg['hparams'])
        print(f">> current augmentation: {self.aug_cfg['function_name']}")
        ########## step 0: augmentation 정의 ##########

        # TODO: 수정(해야할수도)
        ########## step 1: dataset 정의 ##########
        print("[Step 1] Dataset을 정의합니다...")
        dataset_obj = load_object(
            load_module('dataset', self.dataset_cfg['module_name']),
            self.dataset_cfg['cls_name'],
        )
        print(f">> current dataset: {self.dataset_cfg['cls_name']}")

        tr_dir = os.path.join(self.dataset_cfg['hparams']['root_dir'], 'train')
        full_dataset = dataset_obj(tr_dir, None)
        targets = [label for _, label in full_dataset.samples]
        self.cls_names = full_dataset.classes

        if self.etc_cfg['val_ratio'] > 0.0:
            tr_idx, val_idx = train_test_split(
                range(len(targets)), test_size=self.etc_cfg['val_ratio'], 
                stratify=targets, random_state=self.etc_cfg['seed'], 
            )

            tr_dataset = Subset(
                dataset_obj(tr_dir, aug_obj), tr_idx
                )
            val_dataset = Subset(
                dataset_obj(tr_dir, aug_obj), val_idx
                )
            print(f">> count of train/val imgs: {len(tr_idx)}/{len(val_idx)}")
        else:
            tr_dataset = dataset_obj(tr_dir, aug_obj)
            print(f">> count of train imgs: {len(targets)}")
        ########## step 1: dataset 정의 ##########

        # TODO: custom dataloader가 필요한 경우 수정 (e.g., batch sampler 사용 등)
        ########## step 2. dataloader 정의 ##########
        print("[Step 2] Dataloader를 정의합니다...")
        self.tr_loader = DataLoader(
            tr_dataset, self.dataloader_cfg['hparams']['batch_size'], shuffle=True,
            )
        if self.etc_cfg['val_ratio'] > 0.0:
            self.val_loader = DataLoader(
                val_dataset, self.dataloader_cfg['hparams']['batch_size'], shuffle=False,
            )
        print(f">> current dataloader: default dataloader")
        ########## step 2. dataloader 정의 ##########

        # TODO: timm, hf와 같은 라이브러리 사용시 정상 동작하는지 확인할 것
        ########## step 3. model 정의 ##########
        print("[Step 3] Model을 정의합니다...")
        self.model = load_object(
            load_module('model', self.model_cfg['module_name']),
            self.model_cfg['cls_name']
        )(**self.model_cfg['hparams']).to(self.device)
        print(f">> current model: {self.model_cfg['cls_name']}")
        ########## step 3. model 정의 ##########

        # TODO: 다른 프레임워크의 loss function 사용 시 수정하기
        ########## step 4. loss function 정의 ##########
        print("[Step 4] Loss function을 정의합니다...")
        self.criterion = load_object(nn, self.loss_cfg['cls_name'])()
        print(f">> current loss function: {self.loss_cfg['cls_name']}")
        ########## step 4. loss function 정의 ##########

        ########## step 5. optimizer 정의 ##########
        print("[Step 5] optimizer를 정의합니다...")
        self.optimizer = load_object(optim, self.optim_cfg['cls_name'])(
            self.model.parameters(), **self.optim_cfg['hparams']
            )
        print(f">> current optimizer: {self.optim_cfg['cls_name']}")
        ########## step 5. optimizer 정의 ##########

        # TODO: scheduler 등 추가 정의

    # TODO: 클래스별 정확도 계산이 가능하도록 재구현
    def cal_accuracy(self, preds, targets):
        return 100 * (
            torch.tensor(preds) == torch.tensor(targets)
            ).sum().item() / len(targets)

    def cal_logloss(self, pred_probs, targets):
        return log_loss(
            targets, pred_probs, labels=list(range(len(self.cls_names)))
        )

    # TODO: metric cfg에 따라 자동 적용되도록 수정
    def train(self, epoch):
        self.model.train()
        tr_loss = 0.0

        all_preds, all_targets = [], []
        all_probs, all_labels = [], []

        for imgs, labels in tqdm(self.tr_loader, desc=f"[Epoch {epoch+1}/{self.etc_cfg['epochs']}] Training"):
            self.optimizer.zero_grad()

            imgs, labels = imgs.to(self.device), labels.to(self.device)
            outputs = self.model(imgs)
            loss = self.criterion(outputs, labels)

            loss.backward()
            self.optimizer.step()

            tr_loss += loss.item()

            _, preds = torch.max(outputs, dim=1)
            all_preds.extend(preds.cpu())
            all_targets.extend(labels.cpu())

            probs = F.softmax(outputs, dim=1)
            probs = probs / probs.sum(dim=1, keepdims=True)
            probs = np.clip(probs.detach().cpu().numpy(), 1e-15, 1 - 1e-15)

            all_probs.extend(probs)
            all_labels.extend(labels.detach().cpu().numpy())

        avg_tr_loss = tr_loss / len(self.tr_loader)
        tr_acc = self.cal_accuracy(all_preds, all_targets)
        tr_logloss = self.cal_logloss(all_probs, all_labels)

        if self.etc_cfg['logging']:
            self.wandb_run.log({
                f"Train/{self.loss_cfg['cls_name']}": avg_tr_loss,
                "Train/Accuracy": tr_acc,
                "Train/LogLoss": tr_logloss,
            })

        return avg_tr_loss, tr_acc, tr_logloss

    # TODO: metric cfg에 따라 자동 적용되도록 수정
    def validation(self, epoch):
        self.model.eval()
        val_loss = 0.0

        all_preds, all_targets = [], []
        all_probs, all_labels = [], []

        with torch.no_grad():
            for imgs, labels in tqdm(self.val_loader, desc=f"[Epoch {epoch+1}/{self.etc_cfg['epochs']}] Validation"):
                imgs, labels = imgs.to(self.device), labels.to(self.device)

                outputs = self.model(imgs)
                
                loss = self.criterion(outputs, labels)
                val_loss += loss.item()

                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu())
                all_targets.extend(labels.cpu())

                probs = F.softmax(outputs, dim=1)
                probs = probs / probs.sum(dim=1, keepdims=True)
                probs = np.clip(probs.cpu().numpy(), 1e-15, 1 - 1e-15)

                all_probs.extend(probs)
                all_labels.extend(labels.cpu().numpy())
            
        avg_val_loss = val_loss / len(self.val_loader)
        val_acc = self.cal_accuracy(all_preds, all_targets)
        val_logloss = self.cal_logloss(all_probs, all_labels)

        if self.etc_cfg['logging']:
            self.wandb_run.log({
                f"Validation/{self.loss_cfg['cls_name']}": avg_val_loss,
                "Validation/Accuracy": val_acc,
                "Validation/LogLoss": val_logloss,
            })

        return avg_val_loss, val_acc, val_logloss

    def inference(self, ):
        pass

    def run(self, ):
        """파이프라인 실행 함수"""
        best_logloss = float('inf')

        for epoch in range(self.etc_cfg['epochs']):
            avg_tr_loss, tr_acc, tr_logloss = self.train(epoch)
            print(f"Train {self.loss_cfg['cls_name']}: {avg_tr_loss:.4f} || Train Accuracy: {tr_acc:.4f}% || Train LogLoss: {tr_logloss:.4f}")

            if self.etc_cfg['val_ratio'] > 0.0:
                avg_val_loss, val_acc, val_logloss = self.validation(epoch)
                print(f"Validation {self.loss_cfg['cls_name']}: {avg_val_loss:.4f} || Validation Accuracy : {val_acc:.4f}% || Validation LogLoss: {val_logloss:.4f}")
            
            if self.etc_cfg['saving']:
                if self.etc_cfg['val_ratio'] > 0.0:
                    if val_logloss < best_logloss:
                        best_logloss = val_logloss
                        torch.save(self.model.state_dict(), f'../model/{self.pipe_name}.pth') # TODO: 모델 디렉토리 설정
                        print(f"Best model saved at epoch {epoch + 1} (logloss: {val_logloss:.4f})")
        
                else:
                    if epoch + 1 == self.etc_cfg['epochs']:
                        torch.save(self.model.state_dict(), f'../model/{self.pipe_name}.pth') # TODO: 모델 디렉토리 설정
                        print(f"Fully trained model saved at epoch {epoch + 1}")
