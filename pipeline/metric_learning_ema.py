# built-in library
import os
from tqdm import tqdm

# external library
import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn, update_bn

from pytorch_metric_learning.regularizers import LpRegularizer, SparseCentersRegularizer

import numpy as np
import pandas as pd

# custom modules
from pipeline.base import DefaultPipeline

from pipeline.utils.object import load_object_by_config
from pipeline.utils.submission import make_submission_file
from pipeline.metric.dacon import cal_accuracy, cal_logloss


class MetricLearningWithEMAPipeline(DefaultPipeline):
    def __init__(self, cfg: dict, group_name: str, pipe_name: str):
        super(MetricLearningWithEMAPipeline, self).__init__(
            cfg, group_name, pipe_name
        )

        self.build_for_SoftTripleLoss()
        self.build_for_ema()

    def build_for_SoftTripleLoss(self, ):
        """SoftTripleLoss를 적용하기 위해 필요한 모듈을 추가로 빌드하는 함수
        """
        # DefaultPipeline에 SoftTripleLoss 추가
        self.soft_triple_loss = load_object_by_config(
            self.flow_cfg['loss'], obj_key='name2'
            )(
                weight_regularizer=SparseCentersRegularizer(num_classes=396, centers_per_class=10),
                embedding_size=self.model.backbone.embedding_dim,
                **self.flow_cfg['loss']['name2']['hparams']
            ).to(self.device)
        self.stl_alpha = self.flow_cfg['loss']['name2']['alpha']

        # DefaultPipeline에 Optimizer 추가 (for SoftTripleLoss)
        self.stl_optimizer = load_object_by_config(
            self.flow_cfg['optim'], obj_key='name2'
            )(
                self.soft_triple_loss.parameters(),
                **self.flow_cfg['optim']['name2']['hparams']
            )

        # DefaultPipeline에 Scheduler 추가 (for SoftTripleLoss)
        if len(self.flow_cfg['scheduler'].keys()) > 2:
            scheduler_obj = load_object_by_config(
                self.flow_cfg['scheduler'], obj_key='name2'
                )
            
            if self.flow_cfg['scheduler']['name2']['class'] == 'OneCycleLR':
                self.stl_scheduler = scheduler_obj(
                    self.stl_optimizer, steps_per_epoch=len(self.tr_loader),
                    epochs=self.run_cfg['train']['hparams']['epochs'],
                    **self.flow_cfg['scheduler']['name2']['hparams']
                )
            else:
                self.stl_scheduler = scheduler_obj(
                    self.stl_optimizer, **self.flow_cfg['scheduler']['name2']['hparams']
                )

        return
    
    def build_for_ema(self, ):
        """Exponential Moving Average를 적용하기 위해 필요한 모듈을 추가로 빌드하는 함수
        """
        # hparams
        alpha = 0.992 # 낮춰서도 해보기 or 여러 모델 동시에 돌려보기
        self.ema_update_cycle = 1

        self.ema_model = AveragedModel(
            model=self.model, 
            multi_avg_fn=get_ema_multi_avg_fn(decay=alpha),
        )
        self.ema_model.to(self.device)

    def train(self, epoch):
        self.model.train()
        self.ema_model.train()

        tr_ce_loss = 0.0 # cross-entropy
        tr_st_loss = 0.0 # soft triple

        all_preds, all_probs, all_labels = [], [], []
        description = f"[Epoch {epoch + 1}/{self.run_cfg['train']['hparams']['epochs']}] Training"

        # for imgs, labels in tqdm(self.tr_loader, desc=description):
        for step, data in enumerate(tqdm(self.tr_loader, desc=description), start=1):
            imgs, labels = data
            self.optimizer.zero_grad()
            self.stl_optimizer.zero_grad()

            imgs, labels = imgs.to(self.device), labels.to(self.device)            
            embeddings, outputs = self.model(imgs)

            # cross-entropy loss 계산
            ce_loss = self.criterion(outputs, labels)

            # soft triplet loss 계산
            st_loss = self.soft_triple_loss(embeddings, labels)

            # total loss 계산 및 backward
            loss = ce_loss + self.stl_alpha * st_loss
            loss.backward()

            self.optimizer.step()
            self.stl_optimizer.step()

            # ema update
            if (step % self.ema_update_cycle) == 0:
                self.ema_model.update_parameters(self.model)

            tr_ce_loss += ce_loss.item()
            tr_st_loss += st_loss.item()

            _, preds = torch.max(outputs, dim=1)
            probs = F.softmax(outputs, dim=1)

            all_preds.extend(preds.detach().cpu().numpy())
            all_probs.extend(probs.detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())

            # TODO: step마다 scheduling하는 스케줄러 종류 추가하기
            if self.flow_cfg['scheduler']['flag'] and \
                self.flow_cfg['scheduler']['name']['class'] == 'OneCycleLR':
                self.scheduler.step()

            if len(self.flow_cfg['scheduler'].keys()) > 2 \
                and self.flow_cfg['scheduler']['name2']['class'] == 'OneCycleLR':
                self.stl_scheduler.step()
        
        # TODO; metric cfg에 따라 계산 && logging하도록 수정
        avg_tr_ce_loss = tr_ce_loss / len(self.tr_loader)
        avg_tr_st_loss = tr_st_loss / len(self.tr_loader)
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
        self.ema_model.eval()

        val_ce_loss = 0.0
        val_st_loss = 0.0

        all_preds, all_probs, all_labels = [], [], []
        description = f"[Epoch {epoch + 1}/{self.run_cfg['train']['hparams']['epochs']}] Validation"

        with torch.no_grad():
            for imgs, labels in tqdm(self.val_loader, desc=description):
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                embeddings, outputs = self.ema_model(imgs)

                ce_loss = self.criterion(outputs, labels)
                st_loss = self.soft_triple_loss(embeddings, labels)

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
        model.load_state_dict(
            torch.load(os.path.join(
                self.save_cfg['model_dir'], self.pipe_name + '.pth' if not model_name else model_name + '.pth'
                ))
            )
        model.to(self.device)

        # update bn
        update_bn(self.tr_loader, model, self.device)

        # 추론
        model.eval()
        results = []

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
            self.pipe_name + '.csv' if not model_name else model_name + '.csv',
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
                            torch.save(self.ema_model.module.state_dict(), model_path)
                            print(f"Best model saved at epoch {epoch + 1} (logloss: {val_logloss:.4f})")

                    else:
                        if epoch + 1 == self.run_cfg['train']['hparams']['epochs']:
                            torch.save(self.ema_model.module.state_dict(), model_path)
                            print(f"Fully trained model saved at epoch {epoch + 1}")

                # scheduling
                if self.flow_cfg['scheduler']['flag'] and \
                    self.flow_cfg['scheduler']['name']['class'] != 'OneCycleLR': # TODO: 예외 스케줄러 종류 추가
                    self.scheduler.step()
                
                # stl optimizer scheduling
                if len(self.flow_cfg['scheduler'].keys()) > 2 \
                    and self.flow_cfg['scheduler']['name2']['class'] != 'OneCycleLR':
                    self.stl_scheduler.step()

        # inference
        if self.run_cfg['inference']['flag']:
            self.inference(**self.run_cfg['inference']['hparams'])
        
        return
    