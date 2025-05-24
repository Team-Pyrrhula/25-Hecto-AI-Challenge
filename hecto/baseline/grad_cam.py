from utils import seed_fix, train_parser_arguments, make_train_csv, GradCAM
from models import BaseModel
from configs import TrainConfig
from datasets import TrainDataset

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

def run_gradcam(model_path):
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
        val_batch_size=1,  # 배치 사이즈를 1로 설정하여 개별 이미지 처리
        logging_per=args.logging_per,
        num_workers=args.num_workers,
        criterion=args.criterion,
        optimizer=args.optimizer,
        scheduler=args.scheduler
    )
    
    # GradCAM 결과 저장 폴더 생성
    gradcam_save_dir = os.path.join(config.save_path, 'gradcam_results')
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
    target_layer = model.model.blocks[-1][-1].conv_pwl  # BaseModel 내부의 실제 모델에 접근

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
            # GradCAM 처리 전에 모델을 evaluation 모드로 확실히 설정
            model.eval()
            
            # 입력 텐서가 올바른 디바이스에 있는지 확인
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
            print(f"Input tensor device: {imgs.device}")
            print(f"Model device: {next(model.parameters()).device}")
            continue
    
    # 전체 결과 요약
    accuracy = correct_predictions / total_samples * 100
    print(f"\nValidation Results:")
    print(f"Total samples: {total_samples}")
    print(f"Correct predictions: {correct_predictions}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"GradCAM visualizations saved to: {gradcam_save_dir}")
    
    # 요약 정보를 JSON으로 저장
    summary = {
        "total_samples": total_samples,
        "correct_predictions": correct_predictions,
        "accuracy": accuracy,
        "class_names": class_names.tolist(),
        "model_path": model_path,
        "save_directory": gradcam_save_dir
    }
    
    summary_path = os.path.join(gradcam_save_dir, 'validation_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # 정리
    gradcam.cleanup()

def create_class_wise_summary(gradcam_save_dir, class_names):
    """클래스별 결과 요약 생성"""
    import glob
    
    # 각 클래스별 결과 분석
    class_results = {}
    for class_name in class_names:
        class_results[class_name] = {
            'total': 0,
            'correct': 0,
            'files': []
        }
    
    # 저장된 파일들 분석
    image_files = glob.glob(os.path.join(gradcam_save_dir, 'gradcam_*.png'))
    
    for file_path in image_files:
        filename = os.path.basename(file_path)
        parts = filename.split('_')
        
        if len(parts) >= 6:
            true_class = parts[3]  # true_클래스명
            pred_class = parts[5].replace('.png', '')  # pred_클래스명
            
            if true_class in class_results:
                class_results[true_class]['total'] += 1
                class_results[true_class]['files'].append(filename)
                
                if true_class == pred_class:
                    class_results[true_class]['correct'] += 1
    
    # 클래스별 정확도 계산 및 저장
    class_summary = {}
    for class_name, results in class_results.items():
        if results['total'] > 0:
            accuracy = results['correct'] / results['total'] * 100
            class_summary[class_name] = {
                'total_samples': results['total'],
                'correct_predictions': results['correct'],
                'accuracy': accuracy,
                'sample_files': results['files'][:5]  # 처음 5개 파일만 저장
            }
    
    # 클래스별 요약 저장
    class_summary_path = os.path.join(gradcam_save_dir, 'class_wise_summary.json')
    with open(class_summary_path, 'w') as f:
        json.dump(class_summary, f, indent=2)
    
    print(f"\nClass-wise summary saved to: {class_summary_path}")
    
    # 클래스별 정확도 출력
    print("\nClass-wise Accuracy:")
    for class_name, summary in class_summary.items():
        print(f"{class_name}: {summary['accuracy']:.2f}% ({summary['correct_predictions']}/{summary['total_samples']})")

def create_confusion_visualization(gradcam_save_dir, class_names):
    """혼동행렬 시각화 생성"""
    import glob
    from sklearn.metrics import confusion_matrix
    import seaborn as sns
    
    true_labels = []
    pred_labels = []
    
    # 저장된 파일들에서 예측 결과 추출
    image_files = glob.glob(os.path.join(gradcam_save_dir, 'gradcam_*.png'))
    
    for file_path in image_files:
        filename = os.path.basename(file_path)
        parts = filename.split('_')
        
        if len(parts) >= 6:
            true_class = parts[3]
            pred_class = parts[5].replace('.png', '')
            
            if true_class in class_names and pred_class in class_names:
                true_labels.append(true_class)
                pred_labels.append(pred_class)
    
    if len(true_labels) > 0:
        # 혼동행렬 생성
        cm = confusion_matrix(true_labels, pred_labels, labels=class_names)
        
        # 시각화
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix - Validation Set')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        # 저장
        cm_path = os.path.join(gradcam_save_dir, 'confusion_matrix.png')
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Confusion matrix saved to: {cm_path}")

if __name__ == "__main__":
    model_path = "../save/2025_05_19_12_29/models/4_0.9284.pt"  # 모델 경로 지정
    run_gradcam(model_path)
    
    # 추가 분석 실행 (선택사항)
    # gradcam_save_dir에서 클래스별 요약과 혼동행렬 생성
    # create_class_wise_summary(gradcam_save_dir, class_names)
    # create_confusion_visualization(gradcam_save_dir, class_names)