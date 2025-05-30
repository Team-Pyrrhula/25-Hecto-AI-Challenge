# built-in library
import os
from tqdm import tqdm
from datetime import datetime
from pprint import pprint

# external library
from sklearn.model_selection import train_test_split

import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from pytorch_metric_learning.losses import SoftTripleLoss
from pytorch_metric_learning.regularizers import SparseCentersRegularizer

import numpy as np
import pandas as pd

import wandb

# custom modules
from pipeline.utils.cfg import split_cfg
from pipeline.utils.seed import seed_everything
from pipeline.utils.object import load_object_by_config
from pipeline.utils.device import get_udevice
from pipeline.utils.submission import make_submission_file
from pipeline.metric.dacon import cal_accuracy, cal_logloss

# TODO: 상수 조정
# SoftTripleLoss Alpha
STL_ALPHA = 1.0


# TODO: SoftTripleLoss 적용했을 때 정상적으로 동작하는지 확인하기
class MetricLearningPipeline:
    def __init__(self, cfg: dict, group_name: str, pipe_name: str):
        self.name_cfg, self.flow_cfg, self.run_cfg, \
            self.log_cfg, self.save_cfg, self.etc_cfg = split_cfg(cfg)
        
        self.pipe_name = \
            f'{datetime.now().strftime("%Y%m%d%H%M%S")}_{pipe_name}'
        
        # wandb init
        if self.log_cfg['flag'] == True:
            self.wandb_run = wandb.init(
                name=self.pipe_name,
                group=group_name,
                config=cfg,
                **self.log_cfg['wandb_info']
            )

        # build pipeline
        print(f"[[ {self.pipe_name} overview ]]")
        print('-' * 60)
        pprint(cfg)
        print('-' * 60)

        seed_everything(self.etc_cfg['seed'])
        self.device = get_udevice()
        self.build()

    def build(self, ):
        """pipeline build
        """
        print("Pipeline을 생성합니다...")
        
        # step 0: augmentation (transformation) 방식 정의
        aug_obj = load_object_by_config(self.flow_cfg['augmentation'])
        self.aug_obj = aug_obj(
            **self.flow_cfg['augmentation']['name']['hparams']
        )

        # step 1-0: dataset 정의
        dataset_obj = load_object_by_config(self.flow_cfg['dataset'])
        
        # step 1-1: dataset 생성
        if self.run_cfg['train']['flag']:
            tr_dir = os.path.join(
                self.flow_cfg['dataset']['name']['hparams']['root_dir'], 'train'
            )
            full_dataset = dataset_obj(tr_dir)
            targets = [label for _, label in full_dataset.samples]
            self.cls_names = full_dataset.classes

            # 학습/검증 데이터셋 분리
            if self.run_cfg['validation']['flag']:
                tr_idx, val_idx = train_test_split(
                    range(len(targets)), stratify=targets,
                    random_state=self.etc_cfg['seed'],
                    **self.run_cfg['validation']['hparams']
                )
                self.tr_dataset = Subset(
                    dataset_obj(tr_dir, self.aug_obj.train_aug()),
                    tr_idx
                )
                self.val_dataset = Subset(
                    dataset_obj(tr_dir, self.aug_obj.validation_aug()),
                    val_idx
                )
                print(f">> count of train/val imgs: {len(tr_idx)}/{len(val_idx)}")
            # 학습 데이터셋만
            else:
                self.tr_dataset = dataset_obj(
                    tr_dir, self.aug_obj.train_aug()
                )
                print(f">> count of train imgs: {len(targets)}")

        # optional step: sampler 정의 및 생성
        if self.flow_cfg['sampler']['flag']:
            sampler_obj = load_object_by_config(self.flow_cfg['sampler'])
            self.sampler = sampler_obj(
                labels=[i for i in range(len(self.cls_names))],
                **self.flow_cfg['sampler']['name']['hparams']
            )

        # optional step: miner 정의 및 생성
        if self.flow_cfg['miner']['flag']:
            miner_obj = load_object_by_config(self.flow_cfg['miner'])
            self.miner = miner_obj(
                **self.flow_cfg['miner']['name']['hparams']
            )

        # step 2-0: dataloader 정의
        dataloader_obj = load_object_by_config(self.flow_cfg['dataloader'])

        # step 2-1: dataloader 생성
        if self.run_cfg['train']['flag']:
            if self.flow_cfg['sampler']['flag']:
                # train
                self.tr_loader = dataloader_obj(
                    self.tr_dataset,
                    sampler=self.sampler,
                    **self.flow_cfg['dataloader']['name']['hparams']
                )
            else:
                self.tr_loader = dataloader_obj(
                    self.tr_dataset,
                    shuffle=True,
                    **self.flow_cfg['dataloader']['name']['hparams']
                )
            # validation
            if self.run_cfg['validation']['flag']:
                self.val_loader = dataloader_obj(
                    self.val_dataset,
                    shuffle=False,
                    **self.flow_cfg['dataloader']['name']['hparams']
                )

        # step 3: model 정의 및 생성
        architecture_obj = load_object_by_config(self.flow_cfg['model']['architecture'])
        self.model = architecture_obj(
            self.flow_cfg['model']['backbone'], 
            self.flow_cfg['model']['classifier'],
            **self.flow_cfg['model']['architecture']['name']['hparams']
        ).to(self.device)

        # step 4: loss function 정의 및 생성
        if self.flow_cfg['loss']['flag']:
            criterion_obj = load_object_by_config(self.flow_cfg['loss'])
            self.criterion = criterion_obj()

        # TODO: hparams 조정해보기
        self.soft_triple_loss = SoftTripleLoss(
            num_classes=396,
            embedding_size=2048,
            centers_per_class=10,
            la=20, gamma=0.1, margin=0.01,
            weight_regularizer=SparseCentersRegularizer( # TODO: regularizer 추가해서 실험
                num_classes=396, centers_per_class=10
            )
        ).to(self.device)

        # step 5: optimizer 정의 및 생성
        if self.flow_cfg['optim']['flag']:
            optimizer_obj = load_object_by_config(self.flow_cfg['optim'])
            self.optimizer = optimizer_obj(
                self.model.parameters(), **self.flow_cfg['optim']['name']['hparams']
            )

        # TODO: soft triple loss optimizer lr 조정하기
        self.stl_optimizer = optimizer_obj(
            self.soft_triple_loss.parameters(), lr=0.0001
        )

        # step 6: scheduler 정의
        if self.flow_cfg['scheduler']['flag']:
            scheduler_obj = load_object_by_config(self.flow_cfg['scheduler'])
            if self.flow_cfg['scheduler']['name']['class'] == 'OneCycleLR':
                self.scheduler = scheduler_obj(
                    self.optimizer, steps_per_epoch=len(self.tr_loader),
                    epochs=self.run_cfg['train']['hparams']['epochs'],
                    **self.flow_cfg['scheduler']['name']['hparams']
                )
            else:
                self.scheduler = scheduler_obj(
                    self.optimizer, **self.flow_cfg['scheduler']['name']['hparams']
                )

        # TODO: metric 정의

    def train(self, epoch):
        self.model.train()

        tr_ce_loss = 0.0 # cross-entropy
        tr_st_loss = 0.0 # soft triple

        all_preds, all_probs, all_labels = [], [], []
        description = f"[Epoch {epoch + 1}/{self.run_cfg['train']['hparams']['epochs']}] Training"

        for imgs, labels in tqdm(self.tr_loader, desc=description):
            self.optimizer.zero_grad()
            self.stl_optimizer.zero_grad()

            imgs, labels = imgs.to(self.device), labels.to(self.device)            
            embeddings, outputs = self.model(imgs)

            # cross-entropy loss 계산
            ce_loss = self.criterion(outputs, labels)

            # soft triplet loss 계산
            st_loss = self.soft_triple_loss(embeddings, labels)

            # total loss 계산
            loss = ce_loss + STL_ALPHA * st_loss
            loss.backward()

            self.optimizer.step()
            self.stl_optimizer.step()

            tr_ce_loss += ce_loss.item()
            tr_st_loss += st_loss.item()

            _, preds = torch.max(outputs, dim=1)
            probs = F.softmax(outputs, dim=1)

            probs = probs / probs.sum(dim=1, keepdims=True)
            probs = np.clip(probs.detach().cpu().numpy(), 1e-15, 1 - 1e-15)

            all_preds.extend(preds.detach().cpu().numpy())
            all_probs.extend(probs)
            all_labels.extend(labels.detach().cpu().numpy())

            # TODO: step마다 scheduling하는 스케줄러 종류 추가하기
            if self.flow_cfg['scheduler']['flag'] and \
                self.flow_cfg['scheduler']['name']['class'] == 'OneCycleLR':
                self.scheduler.step()
        
        # TODO; metric cfg에 따라 계산 && logging하도록 수정
        avg_tr_ce_loss = ce_loss / len(self.tr_loader)
        avg_tr_st_loss = st_loss / len(self.tr_loader)
        tr_acc = cal_accuracy(all_preds, all_labels)
        tr_logloss = cal_logloss(all_probs, all_labels, self.cls_names)

        if self.log_cfg['flag']:
            self.wandb_run.log({
                f"Train/{self.flow_cfg['loss']['name']['class']}": avg_tr_ce_loss,
                "Train/SoftTripleLoss": avg_tr_st_loss,
                "Train/Accuracy": tr_acc,
                "Train/LogLoss": tr_logloss,
            })

        return avg_tr_ce_loss, avg_tr_st_loss, tr_acc, tr_logloss

    def validation(self, epoch):
        self.model.eval()

        val_ce_loss = 0.0
        val_st_loss = 0.0

        all_preds, all_probs, all_labels = [], [], []
        description = f"[Epoch {epoch + 1}/{self.run_cfg['train']['hparams']['epochs']}] Validation"

        with torch.no_grad():
            for imgs, labels in tqdm(self.val_loader, desc=description):
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                embeddings, outputs = self.model(imgs)

                ce_loss = self.criterion(outputs, labels)
                st_loss = self.soft_triple_loss(embeddings, labels)

                # TODO: 다시 log하기 (+ 연산자를 빼먹음;;)
                val_ce_loss += ce_loss.item()
                val_st_loss += st_loss.item()

                _, preds = torch.max(outputs, dim=1)
                probs = F.softmax(outputs, dim=1)

                probs = probs / probs.sum(dim=1, keepdims=True)
                probs = np.clip(probs.detach().cpu().numpy(), 1e-15, 1 - 1e-15)

                all_preds.extend(preds.detach().cpu().numpy())
                all_probs.extend(probs)
                all_labels.extend(labels.detach().cpu().numpy())

        avg_val_ce_loss = val_ce_loss / len(self.val_loader)
        avg_val_st_loss = val_st_loss / len(self.val_loader)
        val_acc = cal_accuracy(all_preds, all_labels)
        val_logloss = cal_logloss(all_probs, all_labels, self.cls_names)

        if self.log_cfg['flag']:
            self.wandb_run.log({
                f"Validation/{self.flow_cfg['loss']['name']['class']}": avg_val_ce_loss,
                "Validation/SoftTripleLoss": avg_val_st_loss,
                "Validation/Accuracy": val_acc,
                "Validation/LogLoss": val_logloss,
            })

        return avg_val_ce_loss, avg_val_st_loss, val_acc, val_logloss
    
    # TODO: 나중에 inference.py로 분리하는 것 고려해보기
    # TODO: inference only >> pipe_name 주의하기
    def inference(self, model_name):
        print("<<< Inference >>>")

        tt_dir = os.path.join(
            self.flow_cfg['dataset']['name']['hparams']['root_dir'], 'test'
        )
        dataset_obj = load_object_by_config(self.flow_cfg['dataset'])
        dataloader_obj = load_object_by_config(self.flow_cfg['dataloader'])

        tt_dataset = dataset_obj(
            tt_dir, transform=self.aug_obj.test_aug(), is_test=True
        )
        tt_loader = dataloader_obj(
            tt_dataset, shuffle=False,
            batch_size=self.flow_cfg['dataloader']['name']['hparams']['batch_size']
        )

        architecture_obj = load_object_by_config(self.flow_cfg['model']['architecture'])
        model = architecture_obj(
            self.flow_cfg['model']['backbone'], 
            self.flow_cfg['model']['classifier'],
            **self.flow_cfg['model']['architecture']['name']['hparams']
        )
        model.load_state_dict(torch.load(
            os.path.join(self.save_cfg['model_dir'], 
                         self.pipe_name + '.pth' if not model_name else model_name + '.pth'), 
                         map_location=self.device))
        model.to(self.device)

        # 추론
        model.eval()
        results = []

        # TODO: SoftTripleLoss로 추론해보기 또는 분류기와 합쳐보기
        with torch.no_grad():
            for imgs in tqdm(tt_loader, desc="Inference"):
                imgs = imgs.to(self.device)
                _, outputs = model(imgs)
                probs = F.softmax(outputs, dim=1)

                for prob in probs.cpu():
                    result = {
                        self.cls_names[i]: prob[i].item() for i in range(len(self.cls_names))
                    }
                    results.append(result)
        
        pred_df = pd.DataFrame(results)

        # 제출 파일 생성
        make_submission_file(
            pred_df,
            self.flow_cfg['dataset']['name']['hparams']['root_dir'],
            self.save_cfg['submission_dir'],
            self.pipe_name + 'csv' if not model_name else model_name + '.csv',
        )
    
    def run(self, ):
        """pipline 실행
        """
        if not self.run_cfg['train']['flag'] and \
            not self.run_cfg['validation']['flag'] and \
            not self.run_cfg['inference']['flag']:
            raise RuntimeError

        # training
        if self.run_cfg['train']['flag']:
            print("<<< Training >>>")

            best_logloss = float('inf')
            for epoch in range(self.run_cfg['train']['hparams']['epochs']):
                avg_tr_ce_loss, avg_tr_st_loss, \
                    tr_acc, tr_logloss = self.train(epoch)

                print(f"Train {self.flow_cfg['loss']['name']['class']}: {avg_tr_ce_loss:.4f} ||", end=" ")
                print(f"Train Soft Triple Loss: {avg_tr_st_loss:.4f} ||", end=" ")
                print(f"Train Accuracy: {tr_acc:.4f} ||", end=" ")
                print(f"Train LogLoss: {tr_logloss:.4f}")

                # validation
                if self.run_cfg['validation']['flag']:
                    avg_val_ce_loss, avg_val_st_loss, val_acc, val_logloss = self.validation(epoch)
                    
                    print(f"Validation {self.flow_cfg['loss']['name']['class']}: {avg_val_ce_loss:.4f} ||", end=" ")
                    print(f"Validation Soft Triple Loss: {avg_val_st_loss:.4f} ||", end=" ")
                    print(f"Validation Accuracy: {val_acc:.4f} ||", end=" ")
                    print(f"Validation LogLoss: {val_logloss:.4f}")

                # save model
                if self.save_cfg['flag']:
                    if not os.path.isdir(self.save_cfg['model_dir']):
                        os.mkdir(self.save_cfg['model_dir'])

                    model_path = os.path.join(
                        self.save_cfg['model_dir'],
                        self.pipe_name + '.pth'
                        )
                    if self.run_cfg['validation']['flag']:
                        if val_logloss < best_logloss:
                            best_logloss = val_logloss
                            torch.save(self.model.state_dict(), model_path)
                            print(f"Best model saved at epoch {epoch + 1} (logloss: {val_logloss:.4f})")

                    else:
                        if epoch + 1 == self.run_cfg['train']['hparams']['epochs']:
                            torch.save(self.model.state_dict(), model_path)
                            print(f"Fully trained model saved at epoch {epoch + 1}")

                # scheduling
                if self.flow_cfg['scheduler']['flag'] and \
                    self.flow_cfg['scheduler']['name']['class'] != 'OneCycleLR': # TODO: 예외 스케줄러 종류 추가
                    self.scheduler.step()

        # inference
        if self.run_cfg['inference']['flag']:
            self.inference()
        
        return
    