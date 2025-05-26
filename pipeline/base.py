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

import numpy as np
import pandas as pd

import wandb

# custom modules
from pipeline.utils.cfg import split_cfg
from pipeline.utils.seed import seed_everything
from pipeline.utils.object import load_object_by_config
from pipeline.utils.device import get_udevice
from pipeline.metric.dacon import cal_accuracy, cal_logloss


# TODO: triplet loss 도입
# TODO: batch sampling + custom dataloader 구현
# TODO: inference 메소드 분리하기
class CustomPipeline:
    def __init__(self, cfg: dict, pipe_name: str):
        self.name_cfg, self.flow_cfg, self.run_cfg, \
            self.log_cfg, self.save_cfg, self.etc_cfg = split_cfg(cfg)
        
        self.pipe_name = \
            f'{datetime.now().strftime("%Y%m%d%H%M%S")}_{pipe_name}'
        
        # wandb init
        if self.log_cfg['flag'] == True:
            self.wandb_run = wandb.init(
                name=self.pipe_name,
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

        # TODO: custom dataloader 추가
        # step 2-0: dataloader 정의
        dataloader_obj = load_object_by_config(self.flow_cfg['dataloader'])

        # step 2-1: dataloader 생성
        if self.run_cfg['train']['flag']:
            # train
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

        # step 3-0: model 정의
        model_obj = load_object_by_config(self.flow_cfg['model'])

        # step 3-1: model 생성
        self.model = model_obj(
            **self.flow_cfg['model']['name']['hparams']
            ).to(self.device)

        # step 4: loss function 정의 및 생성
        if self.flow_cfg['loss']['flag']:
            criterion_obj = load_object_by_config(self.flow_cfg['loss'])
            self.criterion = criterion_obj() # TODO: loss function hparams 필요한 경우 추가

        # step 5: optimizer 정의 및 생성
        if self.flow_cfg['optim']['flag']:
            optimizer_obj = load_object_by_config(self.flow_cfg['optim'])
            self.optimizer = optimizer_obj(
                self.model.parameters(), **self.flow_cfg['optim']['name']['hparams']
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
        tr_loss = 0.0

        all_preds, all_probs, all_labels = [], [], []
        description = f"[Epoch {epoch + 1}/{self.run_cfg['train']['hparams']['epochs']}] Training"

        for imgs, labels in tqdm(self.tr_loader, desc=description):
            self.optimizer.zero_grad()

            imgs, labels = imgs.to(self.device), labels.to(self.device)            
            outputs = self.model(imgs)
            loss = self.criterion(outputs, labels)

            loss.backward()
            self.optimizer.step()

            tr_loss += loss.item()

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
        avg_tr_loss = tr_loss / len(self.tr_loader)
        tr_acc = cal_accuracy(all_preds, all_labels)
        tr_logloss = cal_logloss(all_probs, all_labels, self.cls_names)

        if self.log_cfg['flag']:
            self.wandb_run.log({
                f"Train/{self.flow_cfg['loss']['name']['class']}": avg_tr_loss,
                "Train/Accuracy": tr_acc,
                "Train/LogLoss": tr_logloss,
            })

        return avg_tr_loss, tr_acc, tr_logloss

    def validation(self, epoch):
        self.model.eval()
        val_loss = 0.0

        all_preds, all_probs, all_labels = [], [], []
        description = f"[Epoch {epoch + 1}/{self.run_cfg['train']['hparams']['epochs']}] Validation"

        with torch.no_grad():
            for imgs, labels in tqdm(self.val_loader, desc=description):
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                outputs = self.model(imgs)
                loss = self.criterion(outputs, labels)

                val_loss += loss.item()

                _, preds = torch.max(outputs, dim=1)
                probs = F.softmax(outputs, dim=1)

                probs = probs / probs.sum(dim=1, keepdims=True)
                probs = np.clip(probs.detach().cpu().numpy(), 1e-15, 1 - 1e-15)

                all_preds.extend(preds.detach().cpu().numpy())
                all_probs.extend(probs)
                all_labels.extend(labels.detach().cpu().numpy())

        avg_val_loss = val_loss / len(self.val_loader)
        val_acc = cal_accuracy(all_preds, all_labels)
        val_logloss = cal_logloss(all_probs, all_labels, self.cls_names)

        if self.log_cfg['flag']:
            self.wandb_run.log({
                f"Validation/{self.flow_cfg['loss']['name']['class']}": avg_val_loss,
                "Validation/Accuracy": val_acc,
                "Validation/LogLoss": val_logloss,
            })

        return avg_val_loss, val_acc, val_logloss

    # TODO: 나중에 inference.py로 분리하는 것 고려해보기
    # TODO: 추론 과정 출력하기 + 추론 과정 재구조화
    def inference(self, ):
        print("<<< Inference >>>")

        # dataloader 생성
        tt_dir = os.path.join(self.dataset_cfg['hparams']['root_dir'], 'test')
        tt_dataset = self.dataset_obj(
            tt_dir, transform=self.aug_obj.test_aug(), is_test=True
        )
        tt_loader = DataLoader(
            tt_dataset, batch_size=self.dataloader_cfg['hparams']['batch_size'],
            shuffle=False
            )

        # model 로드
        model = load_object(
            load_module('model', self.model_cfg['module_name']),
            self.model_cfg['cls_name']
        )(**self.model_cfg['hparams'])
        model.load_state_dict(torch.load(
            os.path.join(self.save_cfg['model_dir'], self.pipe_name) + '.pth',
            map_location=self.device
            ))
        model.to(self.device)

        # 추론
        model.eval()
        results = []

        with torch.no_grad():
            for imgs in tqdm(tt_loader, desc="Inference"):
                imgs = imgs.to(self.device)
                outputs = model(imgs)
                probs = F.softmax(outputs, dim=1)

                for prob in probs.cpu():
                    result = {
                        self.cls_names[i]: prob[i].item() for i in range(len(self.cls_names))
                    }
                    results.append(result)
        
        pred = pd.DataFrame(results)

        # submission file 생성
        submission = pd.read_csv(
            os.path.join(self.dataset_cfg['hparams']['root_dir'], 'sample_submission.csv'),
            encoding='utf-8-sig'
        )

        cls_columns = submission.columns[1:]
        pred = pred[cls_columns]

        submission[cls_columns] = pred.values
        submission.to_csv(
            os.path.join(self.save_cfg['submission_dir'], self.pipe_name) + '.csv',
            index=False, encoding='utf-8-sig'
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
                avg_tr_loss, tr_acc, tr_logloss = self.train(epoch)

                print(f"Train {self.flow_cfg['loss']['name']['class']}: {avg_tr_loss:.4f} ||", end=" ")
                print(f"Train Accuracy: {tr_acc:.4f} ||", end=" ")
                print(f"Train LogLoss: {tr_logloss:.4f}")

                # validation
                if self.run_cfg['validation']['flag']:
                    avg_val_loss, val_acc, val_logloss = self.validation(epoch)
                    
                    print(f"Validation {self.flow_cfg['loss']['name']['class']}: {avg_val_loss:.4f} ||", end=" ")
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

# class CustomPipeline:
#     def __init__(self, cfg: dict, pipe_name: str):
#         self.aug_cfg, self.dataset_cfg, self.dataloader_cfg, \
#             self.model_cfg, self.loss_cfg, self.optim_cfg, \
#             self.train_cfg, self.validation_cfg, self.inference_cfg, \
#             self.metric_cfg, self.scheduler_cfg, self.log_cfg, \
#             self.save_cfg, self.etc_cfg = split_cfg(cfg)

#         self.pipe_name = f'{datetime.now().strftime("%Y%m%d%H%M%S")}_{pipe_name}'

#         # wandb init
#         if self.log_cfg['flag'] == True:
#             self.wandb_run = wandb.init(
#                 name=self.pipe_name,
#                 config=cfg,
#                 **self.log_cfg['wandb_info']
#             )
        
#         print(f"{self.pipe_name} overview")
#         print('-' * 60)
#         pprint(cfg)
#         print('-' * 60)

#         print("Pipeline을 생성합니다...")

#         seed_everything(self.etc_cfg['seed'])
#         self.device = get_udevice()

#         self.set_augmentation()
#         self.set_dataset()
#         self.set_dataloader()
#         self.set_model()
#         self.set_loss_function()
#         self.set_optimizer()

#         # optional
#         if self.scheduler_cfg['flag']:
#             self.set_scheduler()

#         # TODO: set_funcName 메소드 추가할때마다 호출하기

#     @print_step_info
#     def set_augmentation(self, ):
#         """augmentation 설정
#         """
#         self.aug_obj = load_object(
#             load_module(self.aug_cfg['module_name']), 
#             self.aug_cfg['cls_name'],
#             )(**self.aug_cfg['hparams'])
#         print(f">> using {self.aug_obj}")

#     @print_step_info
#     def set_dataset(self, ):
#         """dataset 설정
#         """
#         self.dataset_obj = load_object(
#             load_module(self.dataset_cfg['module_name']),
#             self.dataset_cfg['cls_name'],
#         )
#         print(f">> using {self.dataset_obj}")

#         tr_dir = os.path.join(self.dataset_cfg['hparams']['root_dir'], 'train')
#         full_dataset = self.dataset_obj(tr_dir, None)
#         targets = [label for _, label in full_dataset.samples]
#         self.cls_names = full_dataset.classes

#         if self.validation_cfg['flag'] == True:
#             tr_idx, val_idx = train_test_split(
#                 range(len(targets)), test_size=self.validation_cfg['hparams']['val_ratio'], 
#                 stratify=targets, random_state=self.etc_cfg['seed'], 
#             )

#             self.tr_dataset = Subset(
#                 self.dataset_obj(tr_dir, self.aug_obj.train_aug()), tr_idx
#                 )
#             self.val_dataset = Subset(
#                 self.dataset_obj(tr_dir, self.aug_obj.validation_aug()), val_idx
#                 )
#             print(f">> count of train/val imgs: {len(tr_idx)}/{len(val_idx)}")
#         else:
#             self.tr_dataset = self.dataset_obj(tr_dir, self.aug_obj.train_aug())

#     # TODO: custom dataloader 적용하기
#     @print_step_info
#     def set_dataloader(self, ):
#         """dataloader 설정
#         """
#         self.tr_loader = DataLoader(
#             self.tr_dataset, 
#             self.dataloader_cfg['hparams']['batch_size'], 
#             shuffle=True,
#             )
#         if self.validation_cfg['flag'] == True:
#             self.val_loader = DataLoader(
#                 self.val_dataset, 
#                 self.dataloader_cfg['hparams']['batch_size'], 
#                 shuffle=False,
#             )

#     # TODO: 
#     @print_step_info
#     def set_model(self, ):
#         """model 설정
#         """
#         self.model = load_object(
#             load_module(self.model_cfg['module_name']),
#             self.model_cfg['cls_name']
#         )(**self.model_cfg['hparams']).to(self.device)
#         print(f">> using {self.model}")

#     # TODO: 여러 개의 loss function을 하나의 criterion으로 통합하는 방법 알아보기
#     @print_step_info
#     def set_loss_function(self, ):
#         """loss function 설정
#         """
#         self.criterion = load_object(
#             load_module(self.loss_cfg['module_name']),
#             self.loss_cfg['cls_name']
#             )()
#         print(f">> using {self.criterion}")

#     @print_step_info
#     def set_optimizer(self, ):
#         """optimizer 설정
#         """
#         self.optimizer = load_object(
#             load_module(self.optim_cfg['module_name']),
#             self.optim_cfg['cls_name']
#             )(self.model.parameters(), **self.optim_cfg['hparams'])
#         print(f">> using {self.optimizer}")

#     # TODO:
#     @print_step_info
#     def set_scheduler(self, ):
#         if self.scheduler_cfg['cls_name'] == 'OneCycleLR':
#             self.scheduler = load_object(
#                 load_module(self.scheduler_cfg['module_name']),
#                 self.scheduler_cfg['cls_name']
#             )(
#                 self.optimizer, steps_per_epoch=len(self.tr_loader), 
#                 epochs=self.etc_cfg['epochs'], **self.scheduler_cfg['hparams']
#                 )
#         else:
#             self.scheduler = load_object(
#                 load_module(self.scheduler_cfg['module_name']), 
#                 self.scheduler_cfg['cls_name']
#             )(self.optimizer, **self.scheduler_cfg['hparams'])
#         print(f">> using {self.scheduler}")

#     # TODO:
#     @print_step_info
#     def set_metric(self, ):
#         pass

#     # TODO: 클래스별 정확도 계산이 가능하도록 재구현
#     def cal_accuracy(self, preds, targets):
#         return 100 * (
#             torch.tensor(preds) == torch.tensor(targets)
#             ).sum().item() / len(targets)

#     def cal_logloss(self, pred_probs, targets):
#         return log_loss(
#             targets, pred_probs, labels=list(range(len(self.cls_names)))
#         )

#     # TODO: trainer 클래스로 재구조화
#     def train(self, epoch):
#         self.model.train()
#         tr_loss = 0.0

#         all_preds, all_targets = [], []
#         all_probs, all_labels = [], []

#         for imgs, labels in tqdm(self.tr_loader, desc=f"[Epoch {epoch+1}/{self.etc_cfg['epochs']}] Training"):
#             self.optimizer.zero_grad()

#             imgs, labels = imgs.to(self.device), labels.to(self.device)
#             outputs = self.model(imgs)
#             loss = self.criterion(outputs, labels)

#             loss.backward()
#             self.optimizer.step()

#             tr_loss += loss.item()

#             _, preds = torch.max(outputs, dim=1)
#             all_preds.extend(preds.cpu())
#             all_targets.extend(labels.cpu())

#             probs = F.softmax(outputs, dim=1)
#             probs = probs / probs.sum(dim=1, keepdims=True)
#             probs = np.clip(probs.detach().cpu().numpy(), 1e-15, 1 - 1e-15)

#             all_probs.extend(probs)
#             all_labels.extend(labels.detach().cpu().numpy())

#             if self.scheduler_cfg['flag'] and \
#                 self.scheduler_cfg['cls_name'] == 'OneCycleLR':
#                 self.scheduler.step()

#         avg_tr_loss = tr_loss / len(self.tr_loader)
#         tr_acc = self.cal_accuracy(all_preds, all_targets)
#         tr_logloss = self.cal_logloss(all_probs, all_labels)

#         if self.log_cfg['flag'] == True:
#             self.wandb_run.log({
#                 f"Train/{self.loss_cfg['cls_name']}": avg_tr_loss,
#                 "Train/Accuracy": tr_acc,
#                 "Train/LogLoss": tr_logloss,
#             })

#         return avg_tr_loss, tr_acc, tr_logloss

#     # TODO: validation 클래스로 재구조화
#     def validation(self, epoch):
#         self.model.eval()
#         val_loss = 0.0

#         all_preds, all_targets = [], []
#         all_probs, all_labels = [], []

#         with torch.no_grad():
#             for imgs, labels in tqdm(self.val_loader, desc=f"[Epoch {epoch+1}/{self.etc_cfg['epochs']}] Validation"):
#                 imgs, labels = imgs.to(self.device), labels.to(self.device)

#                 outputs = self.model(imgs)
                
#                 loss = self.criterion(outputs, labels)
#                 val_loss += loss.item()

#                 _, preds = torch.max(outputs, 1)
#                 all_preds.extend(preds.cpu())
#                 all_targets.extend(labels.cpu())

#                 probs = F.softmax(outputs, dim=1)
#                 probs = probs / probs.sum(dim=1, keepdims=True)
#                 probs = np.clip(probs.cpu().numpy(), 1e-15, 1 - 1e-15)

#                 all_probs.extend(probs)
#                 all_labels.extend(labels.cpu().numpy())
            
#         avg_val_loss = val_loss / len(self.val_loader)
#         val_acc = self.cal_accuracy(all_preds, all_targets)
#         val_logloss = self.cal_logloss(all_probs, all_labels)

#         if self.log_cfg['flag'] == True:
#             self.wandb_run.log({
#                 f"Validation/{self.loss_cfg['cls_name']}": avg_val_loss,
#                 "Validation/Accuracy": val_acc,
#                 "Validation/LogLoss": val_logloss,
#             })

#         return avg_val_loss, val_acc, val_logloss



#     def run(self, ):
#         """파이프라인 실행 함수"""
#         best_logloss = float('inf')

#         # 학습/검증
#         print("<<< Training >>>")
#         for epoch in range(self.etc_cfg['epochs']):
#             avg_tr_loss, tr_acc, tr_logloss = self.train(epoch)
#             print(f"Train {self.loss_cfg['cls_name']}: {avg_tr_loss:.4f} || Train Accuracy: {tr_acc:.4f}% || Train LogLoss: {tr_logloss:.4f}")

#             if self.validation_cfg['flag'] == True:
#                 avg_val_loss, val_acc, val_logloss = self.validation(epoch)
#                 print(f"Validation {self.loss_cfg['cls_name']}: {avg_val_loss:.4f} || Validation Accuracy : {val_acc:.4f}% || Validation LogLoss: {val_logloss:.4f}")
            
#             if self.save_cfg['flag'] == True:
#                 if self.validation_cfg['flag'] == True:
#                     if val_logloss < best_logloss:
#                         best_logloss = val_logloss
#                         torch.save(
#                             self.model.state_dict(), f"{self.save_cfg['model_dir']}/{self.pipe_name}.pth"
#                             )
#                         print(f"Best model saved at epoch {epoch + 1} (logloss: {val_logloss:.4f})")
        
#                 else:
#                     if epoch + 1 == self.etc_cfg['epochs']:
#                         torch.save(
#                             self.model.state_dict(), f"{self.save_cfg['model_dir']}/{self.pipe_name}.pth"
#                             )
#                         print(f"Fully trained model saved at epoch {epoch + 1}")

#             if self.scheduler_cfg['flag'] and \
#                 self.scheduler_cfg['cls_name'] != 'OneCycleLR':
#                 self.scheduler.step()

#         # 추론
#         if self.inference_cfg['flag'] == True:
#             self.inference()
            