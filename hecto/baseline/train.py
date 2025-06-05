from utils import train_parser_arguments, seed_fix, make_train_csv
from configs import TrainConfig
from datasets import TrainDataset
from models import BaseModel
from transforms import Mixup, CutMix
from losses import MixupLoss, CutMixLoss
import transforms 
import losses

import sys
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader,  WeightedRandomSampler
from tqdm import tqdm
import torch.optim as optim
import torch
import torch.nn.functional as F
import os
import pickle
import gc
import wandb
import random
from collections import Counter
import pandas as pd

def do_train(model, train_dataloader, val_dataloader, criterion, optimizer, scheduler, config, val_criterion, wandb):
    print("✅TRAIN RUN !!!")

    epochs = config.epochs
    best_val_log = {
        'best_val_f1': 0,
        'best_val_acc': 0,
        'best_val_loss' : sys.maxsize,
        'best_epoch': 0
    }
    # 추가 augmentation 
    extra_transform_list = ['base']
    if (config.cutmix):
        extra_transform_list.append('cutmix')
        cutmix_transform = CutMix()
        cutmix_criterion = CutMixLoss(criterion)
    if (config.mixup):
        extra_transform_list.append('mixup')
        mixup_transform = Mixup()
        mixup_criterion = MixupLoss(criterion)

    if (config.cutmix or config.mixup):
        transform = getattr(transforms, config.transform, None)
    else:
        transform = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_preds = []

        for idx, batch in enumerate(tqdm(train_dataloader, desc=f"Epoch {epoch + 1} / {epochs}", leave=False)):
            imgs, label = batch['image'].to(config.device), batch['label'].to(config.device)

            flag = random.choice(extra_transform_list)
            if (flag == 'cutmix'):
                imgs, target_a, target_b, lam = cutmix_transform(imgs, label)
            elif (flag == 'mixup'):
                imgs, target_a, target_b, lam = mixup_transform(imgs, label)
            elif (flag == 'base' and transform is not None):
                imgs = transform(imgs)

            optimizer.zero_grad()
            if (config.centerloss):
                out, centerloss = model(imgs, label)
            else:
                out = model(imgs)

            if (flag == 'base'):
                if config.centerloss:
                    loss = criterion(out, label) + 0.005 * centerloss
                else:
                    loss = criterion(out, label)
            elif (flag == 'cutmix'):
                loss = cutmix_criterion(out, target_a, target_b, lam)
            else:
                loss = mixup_criterion(out, target_a, target_b, lam)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            preds = torch.argmax(F.softmax(out, dim=1), dim=1)
            train_preds.extend(preds.cpu().numpy())

            if (idx+1) % config.logging_iter == 0:
                print(f"[TRAIN LOSSES] : {train_loss / ((idx+1) * config.batch_size):.4f}")
        gc.collect()
        torch.cuda.empty_cache()  # CUDA 캐시 비우기
        print(f"[TOTAL TRAIN LOSS] : {train_loss:.4f}")

        best_val_log, epoch_log = do_val(epoch, model, val_dataloader, val_criterion, config, best_val_log, wandb)
        if config.wandb:
            wandb.log({
                'Train Epoch Loss AVG' : train_loss / (len(train_dataloader) * config.batch_size),
                'Train Epoch Loss' : train_loss,
                'Val Epoch Loss' : epoch_log['val_loss'],
                'Val Epoch Loss AVG' : epoch_log['val_loss'] / (len(val_dataloader) * config.val_batch_size),
                'Val F1' : epoch_log['f1'],
                'Val Acc' : epoch_log['acc'],
            })
        
        scheduler.step()
        # 현재 learning rate 확인
        print(f"Epoch {epoch+1}, Learning Rate: {scheduler.get_last_lr()[0]}")


    # result print
    print("="*10 + "RESULT PRINT" + "="*10)
    print(f"BEST VAL EPOCH : {best_val_log['best_epoch']}")
    print(f"BEST VAL F1 : {best_val_log['best_val_f1']}")
    print(f"BEST VAL ACC : {best_val_log['best_val_acc']}")
    print(f"BEST VAL LOSS : {best_val_log['best_val_loss']}")
    print("="*30)

def do_val(epoch, model, val_dataloader, val_criterion, config, best_val_log, wandb):
    print("✅ VAL RUN !!!")
    epochs = config.epochs
    model.eval()

    val_preds = []
    val_trues = []
    val_loss = 0
    with torch.no_grad():   
        for idx, batch in enumerate(tqdm(val_dataloader, desc=f"Epoch {epoch + 1} / {epochs}", leave=False)):
            imgs, label = batch['image'].to(config.device), batch['label'].to(config.device)

            out = model(imgs)
            loss = val_criterion(out, label)

            val_loss += loss.item()
            preds = torch.argmax(F.softmax(out, dim=1), dim=1)
            val_preds.extend(preds.cpu().numpy())
            val_trues.extend(label.cpu().numpy())


        # carclate val loss
        val_f1 = f1_score(val_trues, val_preds, average='macro', zero_division=1)
        val_acc = accuracy_score(val_trues, val_preds)

        print(f"[{epoch + 1} - VAL F1] : {val_f1:.4f}")
        print(f"[{epoch + 1} - VAL ACC] : {val_acc:.4f}")
        print(f"[{epoch + 1} - VAL LOSS] : {val_loss:.4f}")
        print(f"[{epoch + 1} - MEAN VAL LOSS] : {val_loss / (len(val_dataloader) * config.val_batch_size):.4f}")

        # save
        if (val_loss <= best_val_log['best_val_loss']):
            save_path = os.path.join(config.save_path, config.time, 'models')
            os.makedirs(save_path, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(save_path, f"{epoch+1}_{val_loss:.4f}.pt"))
            print(f"✔️MODEL SAVE : {save_path}")

            best_val_log['best_val_f1'] = val_f1
            best_val_log['best_val_acc'] = val_acc
            best_val_log['best_val_loss'] = val_loss
            best_val_log['best_epoch'] = epoch + 1

        epoch_log = {
            'val_loss': val_loss,
            'f1' : val_f1,
            'acc' : val_acc
        }
            
    gc.collect()
    torch.cuda.empty_cache()
    return (best_val_log, epoch_log)

def train():

    #parser setting
    args = train_parser_arguments()

    # fix seed
    seed_fix(args.seed)


    # make train_csv
    try:
        all_csv = pd.read_csv( os.path.join(args.base_path, args.data_path, 'train.csv'))
    except:
        all_csv = make_train_csv(args.data_path)
    print(all_csv)
    
    # train confing setting
    config = TrainConfig(
        base_path=args.base_path,
        data_path=args.data_path,
        save_path=args.save_path,
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        seed=args.seed,
        model=args.model,
        class_num=args.class_num,
        deep_classifier=args.deep_classifier,
        centerloss=args.centerloss,
        epochs=args.epochs,
        lr=args.lr,
        resize=args.resize,
        val_per=args.val_per,
        train_transform=args.transform,
        val_transform=args.val_transform,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        logging_per=args.logging_per,
        num_workers=args.num_workers,
        criterion=args.criterion,
        optimizer=args.optimizer,
        scheduler=args.scheduler,
        weight_sampler=bool(args.weight_sampler),
        wandb=args.wandb,
        cutmix=args.cutmix,
        mixup=args.mixup
    )

    config.print_config()
    config.config2yaml('train')

    # wandb
    if config.wandb:
        run_name = f'{config.model}_{config.time}'
        wandb_config = {key: value for key, value in config.__dict__.items() if not key.startswith('_')}

        wandb.init(project="hecto", name=run_name, config=wandb_config, dir=config.save_path)

    # label encoding
    le = LabelEncoder()
    all_csv['label'] = le.fit_transform(all_csv['label'])
    label_encoder_save_path = os.path.join(config.save_path, config.time)
    with open(os.path.join(label_encoder_save_path, 'le.pkl'), 'wb') as f:
        pickle.dump(le, f)


    # train val split
    train_df, val_df = train_test_split(all_csv, test_size=config.val_per, random_state=config.seed, stratify=all_csv['label'])
    traindataset = TrainDataset(config, 'train', train_df)
    valdataset = TrainDataset(config, 'val', val_df)

    # weight sampler
    if config.weight_sampler:
        label_counts = Counter(train_df['label'])
        weights = [1/label_counts[label] for label in train_df['label']]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

        train_dataloader = DataLoader(traindataset, batch_size=config.batch_size, sampler=sampler)
    else:
        train_dataloader = DataLoader(traindataset, batch_size=config.batch_size, shuffle=True)
    val_dataloader = DataLoader(valdataset, batch_size=config.val_batch_size)

    # model 
    model = BaseModel(config, pretrain=True).to(config.device)

    # criterion & optimizer & scheduler
    criterion = getattr(losses, config.criterion)()
    val_criterion = getattr(losses, "CrossEntropyLoss")()
    optimizer = getattr(optim, config.optimizer)(model.parameters(), config.lr)

    if config.scheduler == 'StepLR':
        scheduler = getattr(optim.lr_scheduler, config.scheduler)(
            optimizer,
            step_size = config.scheduler_step_size,
            gamma = config.scheduler_gamma
        )
    elif config.scheduler == 'CosineAnnealingLR':
        scheduler = getattr(optim.lr_scheduler, config.scheduler)(
            optimizer,
            T_max = config.scheduler_T_max,
            eta_min = config.scheduler_eta_min
        )
    elif config.scheduler == 'CosineAnnealingWarmRestarts':
        scheduler = getattr(optim.lr_scheduler, config.scheduler)(
            optimizer,
            T_0 = config.scheduler_T_0,
            T_mult = config.scheduler_T_mult,
            eta_min = config.scheduler_eta_min
        )
    
    do_train(model, train_dataloader, val_dataloader, criterion, optimizer, scheduler, config, val_criterion, wandb)
    if config.wandb:
        wandb.finish()

if __name__ == '__main__':
    train()