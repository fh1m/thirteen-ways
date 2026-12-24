"""GPU-optimized DINOv2 feature extraction"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional, Dict


class FastDINOv2FeatureExtractor:
    """GPU-optimized DINOv2 feature extractor"""
    
    def __init__(
        self,
        model_name="dinov2_vits14",
        device="cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.device = device
        print(f"Loading DINOv2: {model_name} on {device}")
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.model.to(self.device)
        self.model.eval()
        
        if self.device == "cuda":
            self.model = self.model.half()
            torch.backends.cudnn.benchmark = True
        
        self.patch_size = self.model.patch_size
        self.embed_dim = self.model.embed_dim
        
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)
        
        if self.device == "cuda":
            self.mean = self.mean.half()
            self.std = self.std.half()
        
        print(f"✓ DINOv2 loaded")
    
    @torch.no_grad()
    def extract_features(self, image_crop) -> Optional[Dict]:
        """Extract features from image crop"""
        if image_crop is None or image_crop.size == 0:
            return None
        
        img_resized = cv2.resize(image_crop, (224, 224))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_tensor = (
            torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        )
        img_tensor = img_tensor.to(self.device)
        
        if self.device == "cuda":
            img_tensor = img_tensor.half()
        
        img_tensor = (img_tensor - self.mean) / self.std
        
        features_dict = self.model.forward_features(img_tensor)
        cls_token = features_dict["x_norm_clstoken"]
        patch_tokens = features_dict["x_norm_patchtokens"]
        
        if self.device == "cuda":
            cls_token = cls_token.float()
            patch_tokens = patch_tokens.float()
        
        return {
            "cls_token": cls_token.cpu().numpy(),
            "patch_tokens": patch_tokens.cpu().numpy(),
        }
    
    def compute_similarity_gpu(self, features1: Optional[Dict], features2: Optional[Dict], mode="cls") -> float:
        """Compute similarity between two feature sets"""
        if features1 is None or features2 is None:
            return 0.0
        
        if mode == "cls":
            cls1 = torch.from_numpy(features1["cls_token"]).to(self.device)
            cls2 = torch.from_numpy(features2["cls_token"]).to(self.device)
            similarity = F.cosine_similarity(cls1, cls2, dim=-1)
            return float(similarity.cpu().item())
        
        elif mode == "patch":
            patches1 = torch.from_numpy(features1["patch_tokens"][0]).to(self.device)
            patches2 = torch.from_numpy(features2["patch_tokens"][0]).to(self.device)
            patches1 = F.normalize(patches1, p=2, dim=-1)
            patches2 = F.normalize(patches2, p=2, dim=-1)
            similarity_matrix = torch.mm(patches1, patches2.T)
            return float(similarity_matrix.mean().cpu().item())
        
        elif mode == "multi":
            cls_sim = self.compute_similarity_gpu(features1, features2, "cls")
            patch_sim = self.compute_similarity_gpu(features1, features2, "patch")
            return 0.6 * cls_sim + 0.4 * patch_sim
        
        return 0.0

