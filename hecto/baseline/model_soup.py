from utils import model_soup_parser_arguments, seed_fix, make_train_csv
from configs import TrainConfig
from datasets import TrainDataset
from models import BaseModel

import torch
import losses
import pandas as pd
import os
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
from torch.utils.data import DataLoader
from collections import OrderedDict
import pickle

def model_soup(weight_files: list[str], save_path: str = None, device: str = "cuda") -> OrderedDict:
    """
    여러 모델 가중치를 CUDA에서 평균내어 수프 모델을 생성합니다.

    Args:
        weight_files (list[str]): 같은 아키텍처를 가진 모델 가중치 파일 경로 리스트
        save_path (str, optional): 수프된 가중치를 저장할 디렉토리 (선택)
        device (str): 연산에 사용할 디바이스 (기본값: "cuda")

    Returns:
        OrderedDict: 평균된 state_dict
    """
    assert len(weight_files) > 0, "최소 하나 이상의 weight file이 필요합니다."
    print("Using weights:", weight_files)

    # 첫 번째 모델 로드 및 초기화
    avg_state_dict = torch.load(os.path.join(save_path, weight_files[0]), map_location=device)
    for key in avg_state_dict:
        avg_state_dict[key] = avg_state_dict[key].clone().to(device)

    num_models = len(weight_files)

    # 나머지 모델 누적
    for weight_file in weight_files[1:]:
        state_dict = torch.load(os.path.join(save_path, weight_file), map_location=device)
        for key in avg_state_dict:
            if avg_state_dict[key].dtype.is_floating_point:
                avg_state_dict[key] += state_dict[key].to(device)

    # 평균 계산 (float 텐서만)
    for key in avg_state_dict:
        if avg_state_dict[key].dtype.is_floating_point:
            avg_state_dict[key] /= num_models
        # LongTensor (예: num_batches_tracked 등)는 그대로 유지

    return avg_state_dict

if __name__ == "__main__":
    
    args = model_soup_parser_arguments()

    # fix seed
    seed_fix(args.seed)

    # make train_csv
    try:
        all_csv = pd.read_csv( os.path.join(args.base_path, args.data_path, 'train.csv'))
    except:
        all_csv = make_train_csv(args.data_path)
    print(all_csv)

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

    sample_submission = pd.read_csv(os.path.join(config.data_path, 'sample_submission.csv'))

    # load label encoding
    with open(os.path.join(args.label_encoder_path), "rb") as f:
        le = pickle.load(f)
    label_to_index = {label: idx for idx, label in enumerate(le.classes_)}
    #sample submission 에서 label에 해당하는 index dict 가져오기
    labels_index_dict =  {col:i-1 for i,col in enumerate(sample_submission.columns) if col != 'ID'}
    assert label_to_index == labels_index_dict, "Label Encoder and Sample Submission index is not equal !!! -> 아직 구현 못했음"

    all_csv['label'] = le.fit_transform(all_csv['label'])
    train_df, val_df = train_test_split(all_csv, test_size=0.2, random_state=config.seed, stratify=all_csv['label'])

    model = BaseModel(config, pretrain=False).to(config.device)
    model_lists = sorted(os.listdir(args.model_save_path), key=lambda x: int(x.split('_')[0]))
    print(model_lists)

    model_soup_weight = model_soup(model_lists[-5:], args.model_save_path, config.device)
    model.load_state_dict(model_soup_weight)

    val_criterion = getattr(losses, "CrossEntropyLoss")()
    valdataset = TrainDataset(config, 'val', val_df)
    val_dataloader = DataLoader(valdataset, batch_size=config.val_batch_size)

    model.eval()
    val_preds = []
    val_trues = []
    val_loss = 0

    with torch.no_grad():
        for idx, batch in enumerate(tqdm(val_dataloader)):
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

        print(f"[VAL F1] : {val_f1:.4f}")
        print(f"[VAL ACC] : {val_acc:.4f}")
        print(f"[VAL LOSS] : {val_loss:.4f}")
        print(f"[MEAN VAL LOSS] : {val_loss / (len(val_dataloader) * config.val_batch_size):.4f}")

    model_save_name = os.path.join(args.model_save_path, "top5_model_soup.pt")
    torch.save(model.state_dict(), model_save_name)
