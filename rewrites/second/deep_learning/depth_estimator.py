"""Monocular depth estimation using MiDaS or ZoeDepth"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional, Tuple


class DepthEstimator:
    """Monocular depth estimation using MiDaS or ZoeDepth"""
    
    def __init__(
        self,
        model_type="midas",
        device="cuda" if torch.cuda.is_available() else "cpu"
    ):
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
    def estimate_depth(self, frame, use_cache=True):
        """Estimate depth map from frame"""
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
        """Extract depth statistics for an object bounding box"""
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
    
    def visualize_depth_map(self, depth_map, colormap=cv2.COLORMAP_INFERNO):
        """Visualize depth map as colored image"""
        depth_normalized = (depth_map - depth_map.min()) / (
            depth_map.max() - depth_map.min() + 1e-8
        )
        depth_normalized = (depth_normalized * 255).astype(np.uint8)
        return cv2.applyColorMap(depth_normalized, colormap)
    
    def clear_cache(self):
        """Clear depth cache"""
        self.depth_cache.clear()

