from utils import seed_fix, train_parser_arguments, make_train_csv
from models import BaseModel
from configs import TrainConfig
from datasets import TrainDataset

from torch.utils.data import DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import os
import json
import torch
from tqdm import tqdm

def per_class(model_path:str):

    args = train_parser_arguments()
    seed_fix(args.seed)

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
        scheduler=args.scheduler
    )
    all_csv = make_train_csv(config.data_path)

    le = LabelEncoder()
    all_csv['label'] = le.fit_transform(all_csv['label'])
    _, val_df = train_test_split(all_csv, test_size=config.val_per, random_state=config.seed, stratify=all_csv['label'])
    class_names = le.inverse_transform(range(config.class_num))

    model = BaseModel(config, pretrain=False).to(config.device)
    model.load_state_dict(torch.load(model_path))

    val_dataset = TrainDataset(config, 'val', val_df)
    val_dataloader = DataLoader(val_dataset, batch_size=config.val_batch_size)

    correct_per_class = torch.zeros(config.class_num)
    total_per_class = torch.zeros(config.class_num)
    
    model.eval()
    with torch.no_grad():
        for idx, batch in enumerate(tqdm(val_dataloader)):
            imgs, labels = batch['image'].to(config.device), batch['label'].to(config.device)

            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)
            for t, p in zip(labels, preds):
                total_per_class[t] += 1
                if t == p:
                    correct_per_class[t] += 1

    accuracy_per_class = torch.where(
    total_per_class == 0,
    torch.tensor(0.0, device=total_per_class.device),  # 👈 디바이스 명시
    correct_per_class / total_per_class
    )

    print(f"\n{'Class':<10}{'Accuracy':<10}{'Correct/Total'}")
    print("=" * 35)
    for i in range(config.class_num):
        correct = int(correct_per_class[i].item())
        total = int(total_per_class[i].item())
        acc = accuracy_per_class[i].item()
        print(f"{i:<10}{class_names[i]}    {acc:.2%}     ({correct}/{total})")

    result_list = []
    for i in range(config.class_num):
        correct = int(correct_per_class[i].item())
        total = int(total_per_class[i].item())
        acc = accuracy_per_class[i].item()
        result_list.append({
            "class": i,
            "class_name": class_names[i],
            "accuracy": round(acc, 6),
            "correct": correct,
            "total": total
        })

    # 전체 평균 보다 적은 class들 따로 저장
    avg_accuracy = sum([r["accuracy"] for r in result_list]) / len(result_list)
    below_avg_result = [r for r in result_list if r["accuracy"] < 0.9]
    below_avg_result = sorted(below_avg_result, key=lambda x: x["accuracy"], reverse=True)

    # ✅ 정확도 기준 정렬 (내림차순)
    model_name = config.model.split("/")[1].split(".")[0]
    output_json_path = os.path.join(config.save_path, model_path.split("\\")[-3], f"{model_name}_per_class.json")
    print(output_json_path)
    result_list = sorted(result_list, key=lambda x: x["accuracy"], reverse=True)
    with open(output_json_path, "w",  encoding='utf-8') as f:
        json.dump(result_list, f, indent=4, ensure_ascii=False)

    below_avg_path= os.path.join(config.save_path, model_path.split("\\")[-3], f"{model_name}_below_avg_per_class.json")
    with open(below_avg_path, "w", encoding='utf-8') as f:
        json.dump(below_avg_result, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    model_path = input().strip()
    per_class(model_path)

