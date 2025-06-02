from utils import seed_fix, train_parser_arguments, make_train_csv
from models import BaseModel
from configs import TrainConfig
from datasets import TrainDataset
from utils import BatchGradCAM, GradCAM  # 위에서 만든 배치 GradCAM import

from torch.utils.data import DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

import os
import json
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm


import matplotlib.pyplot as plt
plt.rcParams['font.family'] = ['Malgun Gothic', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

def run_gradcam_batch(model_path):
    """배치 처리를 사용한 GradCAM 실행"""
    args = train_parser_arguments()
    seed_fix(args.seed)

    all_csv = make_train_csv(args.data_path)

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
        batch_size=args.batch_size,  # 배치 크기 설정
        val_batch_size=args.val_batch_size,  # 검증용 배치 크기도 설정
        logging_per=args.logging_per,
        num_workers=args.num_workers,
        criterion=args.criterion,
        optimizer=args.optimizer,
        scheduler=args.scheduler
    )
    
    # GradCAM 결과 저장 폴더 생성
    gradcam_save_dir = os.path.join(config.save_path, 'gradcam_results_batch')
    os.makedirs(gradcam_save_dir, exist_ok=True)
    
    le = LabelEncoder()
    all_csv['label'] = le.fit_transform(all_csv['label'])
    _, val_df = train_test_split(all_csv, test_size=config.val_per, random_state=config.seed, stratify=all_csv['label'])
    
    model = BaseModel(config, pretrain=False).to(config.device)
    model.load_state_dict(torch.load(model_path))
    val_dataset = TrainDataset(config, 'val', val_df)
    val_dataloader = DataLoader(val_dataset, batch_size=config.val_batch_size, shuffle=False)

    model.eval()
    # 타겟 레이어 설정
    #target_layer = model.encoder.blocks[-1][-1].conv_pwl
    target_layer = model.encoder.stages[3].blocks[2]
    print(target_layer)

    print(f"Target layer: {target_layer}")
    print(f"Processing with batch size: {config.val_batch_size}")

    # 배치 GradCAM 초기화
    gradcam = BatchGradCAM(model, target_layer)
    
    # 클래스명 매핑 (역변환)
    class_names = le.classes_
    
    total_samples = 0
    correct_predictions = 0
    batch_idx = 0
    
    for batch in tqdm(val_dataloader, desc="Processing validation batches"):
        imgs, labels = batch['image'].to(config.device), batch['label'].to(config.device)
        current_batch_size = imgs.shape[0]
        
        # 예측
        with torch.no_grad():
            outputs = model(imgs)
            predicted_classes = outputs.argmax(dim=1)
            confidences = torch.softmax(outputs, dim=1)
        
        # 정확도 계산
        total_samples += current_batch_size
        correct_predictions += (predicted_classes == labels).sum().item()
        
        # 배치별 정확도 정보
        batch_correct = (predicted_classes == labels).sum().item()
        batch_accuracy = batch_correct / current_batch_size * 100
        
        print(f"Batch {batch_idx+1}: {batch_correct}/{current_batch_size} correct ({batch_accuracy:.1f}%)")
        
        try:
            # 배치 GradCAM 시각화 생성 및 저장
            gradcam.save_batch_visualizations(
                input_tensor=imgs,
                save_dir=gradcam_save_dir,
                class_indices=predicted_classes.cpu().numpy(),
                class_names=class_names,
                predictions=predicted_classes.cpu().numpy(),
                true_labels=labels.cpu().numpy(),
                prefix=f"batch_{batch_idx+1:03d}_gradcam"
            )
            
        except Exception as e:
            print(f"Error processing batch {batch_idx+1}: {e}")
            print(f"Input tensor device: {imgs.device}")
            print(f"Model device: {next(model.parameters()).device}")
            continue
        
        batch_idx += 1
    
    # 전체 결과 요약
    accuracy = correct_predictions / total_samples * 100
    print(f"\nValidation Results:")
    print(f"Total samples: {total_samples}")
    print(f"Correct predictions: {correct_predictions}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Batch GradCAM visualizations saved to: {gradcam_save_dir}")
    
    # 요약 정보를 JSON으로 저장
    summary = {
        "total_samples": total_samples,
        "correct_predictions": correct_predictions,
        "accuracy": accuracy,
        "batch_size": config.val_batch_size,
        "total_batches": batch_idx,
        "class_names": class_names.tolist(),
        "model_path": model_path,
        "save_directory": gradcam_save_dir
    }
    
    summary_path = os.path.join(gradcam_save_dir, 'batch_validation_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # 정리
    gradcam.cleanup()
    
    return gradcam_save_dir, class_names

def run_gradcam_single(model_path):
    """기존 단일 이미지 처리 방식 (호환성 유지)"""
    args = train_parser_arguments()
    seed_fix(args.seed)

    all_csv = make_train_csv(args.data_path)

    config = TrainConfig(
        base_path=args.base_path,
        data_path=args.data_path,
        save_path=args.save_path,
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        seed=args.seed,
        model=args.model,
        class_num=args.class_num,
        epochs=args.epochs,
        lr=args.lr,
        resize=args.resize,
        val_per=args.val_per,
        train_transform=args.transform,
        val_transform=args.val_transform,
        batch_size=args.batch_size,
        val_batch_size=1,  # 단일 이미지 처리
        logging_per=args.logging_per,
        num_workers=args.num_workers,
        criterion=args.criterion,
        optimizer=args.optimizer,
        scheduler=args.scheduler
    )
    
    # GradCAM 결과 저장 폴더 생성
    gradcam_save_dir = os.path.join(config.save_path, 'gradcam_results_single')
    os.makedirs(gradcam_save_dir, exist_ok=True)
    
    le = LabelEncoder()
    all_csv['label'] = le.fit_transform(all_csv['label'])
    _, val_df = train_test_split(all_csv, test_size=config.val_per, random_state=config.seed, stratify=all_csv['label'])
    
    model = BaseModel(config, pretrain=False).to(config.device)
    model.load_state_dict(torch.load(model_path))
    val_dataset = TrainDataset(config, 'val', val_df)
    val_dataloader = DataLoader(val_dataset, batch_size=config.val_batch_size, shuffle=False)

    model.eval()
    
    # 타겟 레이어 설정
    target_layer = model.model.blocks[-1][-1].conv_pwl

    print(f"Target layer: {target_layer}")

    gradcam = GradCAM(model, target_layer)
    
    # 클래스명 매핑 (역변환)
    class_names = le.classes_
    
    total_samples = 0
    correct_predictions = 0
    
    for idx, batch in enumerate(tqdm(val_dataloader, desc="Processing validation data")):
        imgs, labels = batch['image'].to(config.device), batch['label'].to(config.device)
        
        # 예측
        outputs = model(imgs)
        predicted_class = outputs.argmax(dim=1).item()
        true_class = labels.item()
        confidence = torch.softmax(outputs, dim=1)[0, predicted_class].item()
        
        # 정확도 계산
        total_samples += 1
        if predicted_class == true_class:
            correct_predictions += 1
        
        # GradCAM 생성
        try:
            model.eval()
            imgs = imgs.to(config.device)
            
            original, cam, overlay = gradcam.visualize(imgs, predicted_class)
            
            # 시각화 생성
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # 원본 이미지
            axes[0].imshow(original)
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            # GradCAM
            im1 = axes[1].imshow(cam, cmap='jet')
            axes[1].set_title('GradCAM')
            axes[1].axis('off')
            plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
            
            # 오버레이
            axes[2].imshow(overlay)
            axes[2].set_title('Overlay')
            axes[2].axis('off')
            
            # 제목에 예측 정보 추가
            prediction_correct = "✓" if predicted_class == true_class else "✗"
            fig.suptitle(f'Sample {idx+1} - True: {class_names[true_class]}, Pred: {class_names[predicted_class]} '
                        f'(Conf: {confidence:.3f}) {prediction_correct}', 
                        fontsize=14, fontweight='bold')
            
            plt.tight_layout()
            
            # 이미지 저장
            save_filename = f'gradcam_{idx+1:04d}_true_{class_names[true_class]}_pred_{class_names[predicted_class]}.png'
            save_path = os.path.join(gradcam_save_dir, save_filename)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            print(f"Error processing sample {idx+1}: {e}")
            continue
    
    # 전체 결과 요약
    accuracy = correct_predictions / total_samples * 100
    print(f"\nValidation Results:")
    print(f"Total samples: {total_samples}")
    print(f"Correct predictions: {correct_predictions}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"GradCAM visualizations saved to: {gradcam_save_dir}")
    
    # 정리
    gradcam.cleanup()
    
    return gradcam_save_dir, class_names

def create_batch_summary(gradcam_save_dir, class_names):
    """배치 처리 결과에 대한 요약 생성"""
    import glob
    from collections import defaultdict
    
    # 배치별 파일 분석
    batch_files = glob.glob(os.path.join(gradcam_save_dir, 'batch_*_gradcam_*.png'))
    
    batch_results = defaultdict(lambda: {'total': 0, 'correct': 0, 'files': []})
    class_results = defaultdict(lambda: {'total': 0, 'correct': 0})
    
    for file_path in batch_files:
        filename = os.path.basename(file_path)
        
        # 배치 정보 추출
        batch_info = filename.split('_')[1]  # batch_001, batch_002, ...
        batch_results[batch_info]['files'].append(filename)
        batch_results[batch_info]['total'] += 1
        
        # 클래스 정보 추출 (파일명에서)
        # 실제 구현시에는 저장된 메타데이터나 다른 방법으로 정확도 정보를 가져와야 함
        
    print(f"Found {len(batch_files)} batch visualization files")
    print(f"Processed {len(batch_results)} batches")

if __name__ == "__main__":

    model_path = "../save/2025_05_27_07_36/models/29_4.4662.pt"
    run_gradcam_batch(model_path)
