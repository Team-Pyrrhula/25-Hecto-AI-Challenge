import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models
import cv2
import numpy as np
import matplotlib.pyplot as plt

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
            # 디바이스 정보 유지
            self.activations = output.detach()
            
        def backward_hook(module, grad_input, grad_output):
            # 디바이스 정보 유지
            if grad_output[0] is not None:
                self.gradients = grad_output[0].detach()
            
        forward_handle = self.target_layer.register_forward_hook(forward_hook)
        backward_handle = self.target_layer.register_backward_hook(backward_hook)
        
        self.hook_handles.extend([forward_handle, backward_handle])

    def generate_cam(self, input_tensor, class_idx=None):
        device = input_tensor.device
        
        # Forward pass
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        class_score = output[0, class_idx]
        class_score.backward(retain_graph=True)
        
        # 디바이스 확인 및 이동
        if self.gradients is None or self.activations is None:
            raise ValueError("Gradients or activations not captured. Check target layer.")
            
        gradients = self.gradients.to(device)
        activations = self.activations.to(device)
        
        # Global average pooling
        weights = torch.mean(gradients, dim=(2, 3))
        
        # Weighted combination
        cam = torch.zeros(activations.shape[2:], dtype=torch.float32, device=device)
        for i, w in enumerate(weights[0]):
            cam += w * activations[0, i, :, :]
        
        # ReLU and normalize
        cam = torch.relu(cam)
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        
        return cam.cpu().numpy()
    
    def visualize(self, input_tensor, class_idx=None, alpha=0.4):
        """
        GradCAM 시각화
        
        Args:
            input_tensor: 입력 텐서
            class_idx: 타겟 클래스 인덱스
            alpha: 오버레이 투명도
            
        Returns:
            원본 이미지, CAM, 오버레이 이미지
        """
        # CAM 생성
        cam = self.generate_cam(input_tensor, class_idx)
        
        # 입력 이미지를 numpy로 변환
        input_img = input_tensor.squeeze().permute(1, 2, 0).cpu().numpy()
        
        # 정규화 해제 (ImageNet 기준)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        input_img = input_img * std + mean
        input_img = np.clip(input_img, 0, 1)
        
        # CAM을 입력 이미지 크기로 리사이즈
        cam_resized = cv2.resize(cam, (input_img.shape[1], input_img.shape[0]))
        
        # CAM을 컬러맵으로 변환
        cam_colored = plt.cm.jet(cam_resized)[:, :, :3]
        
        # 오버레이
        overlay = input_img * (1 - alpha) + cam_colored * alpha
        
        return input_img, cam_resized, overlay
    
    def cleanup(self):
        """Hook 제거"""
        for handle in self.hook_handles:
            handle.remove()


    