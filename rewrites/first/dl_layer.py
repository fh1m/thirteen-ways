"""
Deep Learning Layer - YOLO, Depth Estimation, DINOv2 Feature Extraction

This module encapsulates all deep learning components:
- YOLO object detection and tracking
- MiDaS/ZoeDepth monocular depth estimation  
- DINOv2 vision transformer feature extraction
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from typing import Optional, Tuple, Dict, List
from collections import deque


class DepthEstimator:
    """Monocular depth estimation using MiDaS or ZoeDepth"""

    def __init__(
        self, model_type="midas", device="cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize depth estimator.
        
        Args:
            model_type: "midas" or "zoedepth"
            device: "cuda" or "cpu"
        """
        self.device = device
        self.model_type = model_type

        print(f"Loading {model_type.upper()} depth model on {device}...")

        if model_type == "zoedepth":
            try:
                self.model = torch.hub.load(
                    "isl-org/ZoeDepth", "ZoeD_N", pretrained=True
                )
                print("✓ ZoeDepth loaded")
            except Exception as e:
                print(f"⚠ ZoeDepth failed: {str(e)[:100]}")
                model_type = "midas"
                self.model_type = "midas"

        if model_type == "midas":
            try:
                self.model = torch.hub.load("intel-isl/MiDaS", "DPT_Large")
                self.transform = torch.hub.load(
                    "intel-isl/MiDaS", "transforms"
                ).dpt_transform
                print("✓ MiDaS DPT_Large loaded")
            except:
                self.model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
                self.transform = torch.hub.load(
                    "intel-isl/MiDaS", "transforms"
                ).small_transform
                print("✓ MiDaS_small loaded")

        # Move model to device with safe fallback on CUDA OOM
        try:
            self.model.to(self.device)
        except torch.cuda.OutOfMemoryError:
            print("⚠ Depth model CUDA OOM. Falling back to CPU.")
            self.device = "cpu"
            self.model.to(self.device)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print("⚠ Depth model CUDA OOM. Falling back to CPU.")
                self.device = "cpu"
                self.model.to(self.device)
            else:
                raise
        self.model.eval()

        if self.device == "cuda":
            self.model = self.model.half()
            torch.backends.cudnn.benchmark = True

        self.depth_cache = {}
        self.cache_max_age = 5
        self.frame_count = 0

    @torch.no_grad()
    def estimate_depth(self, frame, use_cache=True) -> np.ndarray:
        """
        Estimate depth map from frame.
        
        Args:
            frame: Input image (BGR)
            use_cache: Whether to use cached depth maps
            
        Returns:
            Depth map (H x W)
        """
        self.frame_count += 1

        if use_cache and "depth_map" in self.depth_cache:
            cache_age = self.frame_count - self.depth_cache.get("frame", 0)
            if cache_age < self.cache_max_age:
                return self.depth_cache["depth_map"]

        if self.model_type == "zoedepth":
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_tensor = (
                torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            )
            img_tensor = img_tensor.to(self.device)
            if self.device == "cuda":
                img_tensor = img_tensor.half()
            depth = self.model.infer(img_tensor)
            depth_map = depth.squeeze().cpu().numpy()
        else:
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_tensor = self.transform(img_rgb).to(self.device)
            if self.device == "cuda":
                img_tensor = img_tensor.half()
            depth = self.model(img_tensor)
            depth = F.interpolate(
                depth.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
            depth_map = depth.cpu().numpy()

        if use_cache:
            self.depth_cache = {"depth_map": depth_map, "frame": self.frame_count}

        return depth_map

    def get_object_depth(self, depth_map, bbox) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """
        Extract depth statistics for bounding box region.
        
        Args:
            depth_map: Depth map from estimate_depth
            bbox: Bounding box [x1, y1, x2, y2]
            
        Returns:
            (mean_depth, median_depth, min_depth)
        """
        x1, y1, x2, y2 = map(int, bbox)
        h, w = depth_map.shape
        x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w))
        y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h))

        if x2 <= x1 or y2 <= y1:
            return None, None, None

        depth_roi = depth_map[y1:y2, x1:x2]
        center_h, center_w = depth_roi.shape[0] // 2, depth_roi.shape[1] // 2
        margin_h, margin_w = max(1, center_h // 3), max(1, center_w // 3)

        center_roi = depth_roi[
            center_h - margin_h : center_h + margin_h,
            center_w - margin_w : center_w + margin_w,
        ]

        depth_values = center_roi.flatten()
        p25, p75 = np.percentile(depth_values, [25, 75])
        iqr = p75 - p25
        lower_bound, upper_bound = p25 - 1.5 * iqr, p75 + 1.5 * iqr
        filtered_depths = depth_values[
            (depth_values >= lower_bound) & (depth_values <= upper_bound)
        ]

        if len(filtered_depths) > 0:
            return (
                float(np.mean(filtered_depths)),
                float(np.median(filtered_depths)),
                float(np.min(filtered_depths)),
            )
        return (
            float(np.mean(center_roi)),
            float(np.median(center_roi)),
            float(np.min(center_roi)),
        )

    def visualize_depth_map(self, depth_map, colormap=cv2.COLORMAP_INFERNO) -> np.ndarray:
        """
        Colorize depth map for visualization.
        
        Args:
            depth_map: Depth map
            colormap: OpenCV colormap
            
        Returns:
            Colorized depth visualization (BGR)
        """
        depth_normalized = (depth_map - depth_map.min()) / (
            depth_map.max() - depth_map.min() + 1e-8
        )
        depth_normalized = (depth_normalized * 255).astype(np.uint8)
        return cv2.applyColorMap(depth_normalized, colormap)

    def clear_cache(self):
        """Clear cached depth maps."""
        self.depth_cache.clear()


class FastDINOv2FeatureExtractor:
    """GPU-optimized DINOv2 feature extraction"""

    def __init__(
        self,
        model_name="dinov2_vits14",
        device="cuda" if torch.cuda.is_available() else "cpu",
    ):
        """
        Initialize DINOv2 feature extractor.
        
        Args:
            model_name: DINOv2 model variant
            device: "cuda" or "cpu"
        """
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
        """
        Extract DINOv2 features from image crop.
        
        Args:
            image_crop: Cropped image (BGR)
            
        Returns:
            Dict with "cls_token" and "patch_tokens" arrays
        """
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

    def compute_similarity_gpu(self, features1, features2, mode="cls") -> float:
        """
        Compute similarity between two feature sets.
        
        Args:
            features1: First feature dict
            features2: Second feature dict
            mode: "cls" (class token), "patch" (patch tokens), or "multi" (weighted)
            
        Returns:
            Similarity score [0, 1]
        """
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


class YOLODetector:
    """YOLO object detection wrapper"""

    def __init__(self, model_path="yolo11n.pt", conf_threshold=0.5, device=None):
        """
        Initialize YOLO detector.
        
        Args:
            model_path: Path to YOLO weights
            conf_threshold: Confidence threshold
            device: "cuda" or "cpu" (auto-detected if None)
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.fp16 = torch.cuda.is_available()
        self.imgsz = 640

    def detect(self, frame, imgsz=None):
        """
        Run YOLO detection.
        
        Args:
            frame: Input image (BGR)
            imgsz: Inference size override
            
        Returns:
            YOLO results object
        """
        imgsz = imgsz or self.imgsz
        try:
            results = self.model.track(
                frame,
                persist=True,
                verbose=False,
                conf=self.conf_threshold,
                device=self.device,
                half=self.fp16,
                imgsz=imgsz,
            )
            return results[0]
        except RuntimeError as e:
            msg = str(e)
            if "CUBLAS_STATUS_ALLOC_FAILED" in msg or "CUDA out of memory" in msg:
                print("⚠ YOLO CUDA allocation failed. Falling back to CPU.")
                self.device = "cpu"
                self.fp16 = False
                results = self.model.track(
                    frame,
                    persist=True,
                    verbose=False,
                    conf=self.conf_threshold,
                    device=self.device,
                    half=self.fp16,
                    imgsz=imgsz,
                )
                return results[0]
            raise
