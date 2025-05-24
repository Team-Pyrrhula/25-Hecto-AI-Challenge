import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models
import cv2
import numpy as np
import matplotlib.pyplot as plt

class BatchGradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        self._register_hooks()
            
    def _register_hooks(self):
        def forward_hook(module, input, output):
            # 디바이스 정보 유지 (배치 처리)
            self.activations = output.detach()
                    
        def backward_hook(module, grad_input, grad_output):
            # 디바이스 정보 유지 (배치 처리)
            if grad_output[0] is not None:
                self.gradients = grad_output[0].detach()
                    
        forward_handle = self.target_layer.register_forward_hook(forward_hook)
        backward_handle = self.target_layer.register_backward_hook(backward_hook)
                
        self.hook_handles.extend([forward_handle, backward_handle])

    def generate_batch_cam(self, input_tensor, class_indices=None):
        """
        배치 단위로 CAM 생성
        
        Args:
            input_tensor: 배치 입력 텐서 (B, C, H, W)
            class_indices: 각 샘플의 타겟 클래스 인덱스 리스트 또는 None
            
        Returns:
            배치 CAM 리스트
        """
        device = input_tensor.device
        batch_size = input_tensor.shape[0]
        
        # Forward pass
        output = self.model(input_tensor)
        
        if class_indices is None:
            class_indices = output.argmax(dim=1).cpu().numpy()
        elif isinstance(class_indices, torch.Tensor):
            class_indices = class_indices.cpu().numpy()
        
        # 각 샘플에 대해 개별적으로 CAM 생성
        batch_cams = []
        
        for i in range(batch_size):
            # 개별 샘플에 대한 backward pass
            self.model.zero_grad()
            class_score = output[i, class_indices[i]]
            class_score.backward(retain_graph=True)
            
            # 디바이스 확인 및 이동
            if self.gradients is None or self.activations is None:
                raise ValueError("Gradients or activations not captured. Check target layer.")
            
            gradients = self.gradients[i:i+1].to(device)  # 현재 샘플의 gradient만 선택
            activations = self.activations[i:i+1].to(device)  # 현재 샘플의 activation만 선택
            
            # Global average pooling
            weights = torch.mean(gradients, dim=(2, 3))
            
            # Weighted combination
            cam = torch.zeros(activations.shape[2:], dtype=torch.float32, device=device)
            for j, w in enumerate(weights[0]):
                cam += w * activations[0, j, :, :]
            
            # ReLU and normalize
            cam = torch.relu(cam)
            if cam.max() > 0:
                cam = (cam - cam.min()) / (cam.max() - cam.min())
            
            batch_cams.append(cam.cpu().numpy())
        
        return batch_cams

    def generate_batch_cam_optimized(self, input_tensor, class_indices=None):
        """
        최적화된 배치 CAM 생성 (더 빠른 처리)
        
        Args:
            input_tensor: 배치 입력 텐서 (B, C, H, W)
            class_indices: 각 샘플의 타겟 클래스 인덱스 텐서 또는 None
            
        Returns:
            배치 CAM 텐서 (B, H, W)
        """
        device = input_tensor.device
        batch_size = input_tensor.shape[0]
        
        # Forward pass
        output = self.model(input_tensor)
        
        if class_indices is None:
            class_indices = output.argmax(dim=1)
        
        # 배치 전체에 대한 backward pass
        self.model.zero_grad()
        
        # One-hot 벡터 생성하여 배치 전체 처리
        one_hot = torch.zeros_like(output)
        one_hot[torch.arange(batch_size), class_indices] = 1.0
        
        # 배치 전체에 대한 loss 계산
        loss = torch.sum(output * one_hot)
        loss.backward(retain_graph=True)
        
        # 디바이스 확인
        if self.gradients is None or self.activations is None:
            raise ValueError("Gradients or activations not captured. Check target layer.")
        
        gradients = self.gradients.to(device)  # (B, C, H, W)
        activations = self.activations.to(device)  # (B, C, H, W)
        
        # Global average pooling for each sample
        weights = torch.mean(gradients, dim=(2, 3))  # (B, C)
        
        # Weighted combination for all samples
        # weights: (B, C) -> (B, C, 1, 1)
        # activations: (B, C, H, W)
        weights = weights.unsqueeze(-1).unsqueeze(-1)
        cam = torch.sum(weights * activations, dim=1)  # (B, H, W)
        
        # ReLU and normalize for each sample
        cam = torch.relu(cam)
        
        # 각 샘플별로 정규화
        for i in range(batch_size):
            if cam[i].max() > 0:
                cam[i] = (cam[i] - cam[i].min()) / (cam[i].max() - cam[i].min())
        
        return cam.cpu().numpy()

    def visualize_batch(self, input_tensor, class_indices=None, alpha=0.4, use_optimized=True):
        """
        배치 단위 GradCAM 시각화
        
        Args:
            input_tensor: 배치 입력 텐서 (B, C, H, W)
            class_indices: 각 샘플의 타겟 클래스 인덱스
            alpha: 오버레이 투명도
            use_optimized: 최적화된 버전 사용 여부
            
        Returns:
            (원본 이미지들, CAM들, 오버레이 이미지들) 튜플
        """
        batch_size = input_tensor.shape[0]
        
        # CAM 생성
        if use_optimized:
            batch_cams = self.generate_batch_cam_optimized(input_tensor, class_indices)
        else:
            batch_cams = self.generate_batch_cam(input_tensor, class_indices)
        
        # 입력 이미지들을 numpy로 변환
        input_imgs = input_tensor.permute(0, 2, 3, 1).cpu().numpy()
        
        # 정규화 해제 (ImageNet 기준)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        input_imgs = input_imgs * std + mean
        input_imgs = np.clip(input_imgs, 0, 1)
        
        batch_originals = []
        batch_cams_resized = []
        batch_overlays = []
        
        for i in range(batch_size):
            input_img = input_imgs[i]
            cam = batch_cams[i] if use_optimized else batch_cams[i]
            
            # CAM을 입력 이미지 크기로 리사이즈
            cam_resized = cv2.resize(cam, (input_img.shape[1], input_img.shape[0]))
            
            # CAM을 컬러맵으로 변환
            cam_colored = plt.cm.jet(cam_resized)[:, :, :3]
            
            # 오버레이
            overlay = input_img * (1 - alpha) + cam_colored * alpha
            
            batch_originals.append(input_img)
            batch_cams_resized.append(cam_resized)
            batch_overlays.append(overlay)
        
        return batch_originals, batch_cams_resized, batch_overlays

    def save_batch_visualizations(self, input_tensor, save_dir, class_indices=None, 
                                class_names=None, predictions=None, true_labels=None, 
                                alpha=0.4, prefix="gradcam_batch"):
        """
        배치 시각화 결과를 파일로 저장
        
        Args:
            input_tensor: 배치 입력 텐서
            save_dir: 저장 디렉토리
            class_indices: 타겟 클래스 인덱스들
            class_names: 클래스 이름 리스트
            predictions: 예측 클래스들
            true_labels: 실제 레이블들
            alpha: 오버레이 투명도
            prefix: 파일명 접두사
        """
        import os
        os.makedirs(save_dir, exist_ok=True)
        batch_size = input_tensor.shape[0]
        originals, cams, overlays = self.visualize_batch(input_tensor, class_indices, alpha)
        for i in range(batch_size):
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # 원본 이미지
            axes[0].imshow(originals[i])
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            # GradCAM
            im1 = axes[1].imshow(cams[i], cmap='jet')
            axes[1].set_title('GradCAM')
            axes[1].axis('off')
            plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
            
            # 오버레이
            axes[2].imshow(overlays[i])
            axes[2].set_title('Overlay')
            axes[2].axis('off')
            
            # 제목 설정
            title = f'Sample {i+1}'
            if predictions is not None and true_labels is not None:
                pred_class = predictions[i]
                true_class = true_labels[i]
                
                if class_names is not None:
                    pred_name = class_names[pred_class] if pred_class < len(class_names) else str(pred_class)
                    true_name = class_names[true_class] if true_class < len(class_names) else str(true_class)
                    title += f' - True: {true_name}, Pred: {pred_name}'
                else:
                    title += f' - True: {true_class}, Pred: {pred_class}'
                
                # 정답 여부 표시
                correct_mark = "✓" if pred_class == true_class else "✗"
                title += f' {correct_mark}'

                if (pred_class != true_class):
                    fig.suptitle(title, fontsize=14, fontweight='bold')
                    plt.tight_layout()
                    
                    # 저장
                    filename = f'{prefix}_{pred_name}_{true_name}.png'
                    save_path = os.path.join(save_dir, filename)
                    plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
                    

        
        print(f"Batch visualizations saved to: {save_dir}")

    def cleanup(self):
        """Hook 제거"""
        for handle in self.hook_handles:
            handle.remove()


# 기존 GradCAM 클래스도 유지 (하위 호환성)
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        self._register_hooks()
            
    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
                    
        def backward_hook(module, grad_input, grad_output):
            if grad_output[0] is not None:
                self.gradients = grad_output[0].detach()
                    
        forward_handle = self.target_layer.register_forward_hook(forward_hook)
        backward_handle = self.target_layer.register_backward_hook(backward_hook)
                
        self.hook_handles.extend([forward_handle, backward_handle])

    def generate_cam(self, input_tensor, class_idx=None):
        device = input_tensor.device
                
        output = self.model(input_tensor)
                
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
                
        self.model.zero_grad()
        class_score = output[0, class_idx]
        class_score.backward(retain_graph=True)
                
        if self.gradients is None or self.activations is None:
            raise ValueError("Gradients or activations not captured. Check target layer.")
                    
        gradients = self.gradients.to(device)
        activations = self.activations.to(device)
                
        weights = torch.mean(gradients, dim=(2, 3))
                
        cam = torch.zeros(activations.shape[2:], dtype=torch.float32, device=device)
        for i, w in enumerate(weights[0]):
            cam += w * activations[0, i, :, :]
                
        cam = torch.relu(cam)
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
                
        return cam.cpu().numpy()

    def visualize(self, input_tensor, class_idx=None, alpha=0.4):
        cam = self.generate_cam(input_tensor, class_idx)
                
        input_img = input_tensor.squeeze().permute(1, 2, 0).cpu().numpy()
                
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        input_img = input_img * std + mean
        input_img = np.clip(input_img, 0, 1)
                
        cam_resized = cv2.resize(cam, (input_img.shape[1], input_img.shape[0]))
                
        cam_colored = plt.cm.jet(cam_resized)[:, :, :3]
                
        overlay = input_img * (1 - alpha) + cam_colored * alpha
                
        return input_img, cam_resized, overlay

    def cleanup(self):
        for handle in self.hook_handles:
            handle.remove()