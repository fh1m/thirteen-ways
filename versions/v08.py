import cv2
import numpy as np
import torch
import torch.nn.functional as F
import argparse
import math
import time
from collections import deque
from ultralytics import YOLO
from typing import Optional, Tuple, Dict, List


class DepthEstimator:
    """
    Monocular depth estimation using ZoeDepth or MiDaS
    """

    def __init__(
        self,
        model_type="zoedepth",
        device="cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.device = device
        self.model_type = model_type

        print(f"Loading {model_type.upper()} depth model on {device}...")

        if model_type == "zoedepth":
            try:
                # ZoeDepth is more accurate but requires specific installation
                self.model = torch.hub.load(
                    "isl-org/ZoeDepth", "ZoeD_NK", pretrained=True
                )
                print("✓ ZoeDepth loaded successfully")
            except Exception as e:
                print(f"⚠ Failed to load ZoeDepth: {e}")
                print("Falling back to MiDaS...")
                model_type = "midas"
                self.model_type = "midas"

        if model_type == "midas":
            # MiDaS is more widely compatible
            self.model = torch.hub.load("intel-isl/MiDaS", "DPT_Large")
            self.transform = torch.hub.load(
                "intel-isl/MiDaS", "transforms"
            ).dpt_transform
            print("✓ MiDaS loaded successfully")

        self.model.to(self.device)
        self.model.eval()

        # Enable optimizations
        if self.device == "cuda":
            self.model = self.model.half()
            torch.backends.cudnn.benchmark = True
            print("✓ FP16 optimization enabled")

        # Cache for depth maps
        self.depth_cache = {}
        self.cache_max_age = 5  # frames
        self.frame_count = 0

    @torch.no_grad()
    def estimate_depth(self, frame, use_cache=True):
        """
        Estimate depth map for entire frame

        Returns:
            depth_map: Depth values (numpy array), lower values = closer
        """
        self.frame_count += 1

        # Check cache
        if use_cache and "depth_map" in self.depth_cache:
            cache_age = self.frame_count - self.depth_cache.get("frame", 0)
            if cache_age < self.cache_max_age:
                return self.depth_cache["depth_map"]

        # Preprocess
        if self.model_type == "zoedepth":
            # ZoeDepth uses RGB input
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_tensor = (
                torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            )
            img_tensor = img_tensor.to(self.device)

            if self.device == "cuda":
                img_tensor = img_tensor.half()

            # Inference
            depth = self.model.infer(img_tensor)
            depth_map = depth.squeeze().cpu().numpy()

        else:  # MiDaS
            # MiDaS preprocessing
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_tensor = self.transform(img_rgb).to(self.device)

            if self.device == "cuda":
                img_tensor = img_tensor.half()

            # Inference
            depth = self.model(img_tensor)
            depth = F.interpolate(
                depth.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

            depth_map = depth.cpu().numpy()

        # Cache result
        if use_cache:
            self.depth_cache = {"depth_map": depth_map, "frame": self.frame_count}

        return depth_map

    def get_object_depth(self, depth_map, bbox):
        """
        Extract depth for specific bounding box

        Args:
            depth_map: Full frame depth map
            bbox: (x1, y1, x2, y2) bounding box

        Returns:
            mean_depth, median_depth, min_depth (in meters if ZoeDepth, relative if MiDaS)
        """
        x1, y1, x2, y2 = map(int, bbox)

        # Ensure valid bounds
        h, w = depth_map.shape
        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h))

        if x2 <= x1 or y2 <= y1:
            return None, None, None

        # Extract depth values in bounding box
        depth_roi = depth_map[y1:y2, x1:x2]

        # Use center region for more stable estimate
        center_h, center_w = depth_roi.shape[0] // 2, depth_roi.shape[1] // 2
        margin_h, margin_w = center_h // 2, center_w // 2

        if margin_h > 0 and margin_w > 0:
            center_roi = depth_roi[
                center_h - margin_h : center_h + margin_h,
                center_w - margin_w : center_w + margin_w,
            ]

            mean_depth = float(np.mean(center_roi))
            median_depth = float(np.median(center_roi))
            min_depth = float(np.min(center_roi))
        else:
            mean_depth = float(np.mean(depth_roi))
            median_depth = float(np.median(depth_roi))
            min_depth = float(np.min(depth_roi))

        return mean_depth, median_depth, min_depth

    def visualize_depth_map(self, depth_map, colormap=cv2.COLORMAP_INFERNO):
        """
        Convert depth map to colorized visualization
        """
        # Normalize to 0-255
        depth_normalized = (depth_map - depth_map.min()) / (
            depth_map.max() - depth_map.min() + 1e-8
        )
        depth_normalized = (depth_normalized * 255).astype(np.uint8)

        # Apply colormap
        depth_colored = cv2.applyColorMap(depth_normalized, colormap)

        return depth_colored

    def clear_cache(self):
        """Clear depth cache"""
        self.depth_cache.clear()


class FastDINOv2FeatureExtractor:
    """GPU-optimized DINOv2 feature extractor with batching"""

    def __init__(
        self,
        model_name="dinov2_vits14",
        device="cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.device = device
        print(f"Loading DINOv2 model: {model_name} on {device}")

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

        print(
            f"DINOv2 loaded: patch_size={self.patch_size}, embed_dim={self.embed_dim}"
        )

    @torch.no_grad()
    def preprocess_batch(self, image_crops):
        """Batch preprocess multiple crops efficiently"""
        batch_tensors = []

        for crop in image_crops:
            if crop is None or crop.size == 0:
                continue

            img_resized = cv2.resize(crop, (224, 224))
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
            batch_tensors.append(img_tensor)

        if not batch_tensors:
            return None

        batch = torch.stack(batch_tensors).to(self.device)

        if self.device == "cuda":
            batch = batch.half()

        batch = (batch - self.mean) / self.std

        return batch

    @torch.no_grad()
    def extract_features_batch(self, image_crops):
        """Extract features from multiple crops in one batch"""
        batch = self.preprocess_batch(image_crops)
        if batch is None:
            return None

        features_dict = self.model.forward_features(batch)
        cls_tokens = features_dict["x_norm_clstoken"]
        patch_tokens = features_dict["x_norm_patchtokens"]

        if self.device == "cuda":
            cls_tokens = cls_tokens.float()
            patch_tokens = patch_tokens.float()

        results = []
        for i in range(cls_tokens.shape[0]):
            results.append(
                {
                    "cls_token": cls_tokens[i : i + 1].cpu().numpy(),
                    "patch_tokens": patch_tokens[i : i + 1].cpu().numpy(),
                }
            )

        return results

    @torch.no_grad()
    def extract_features(self, image_crop):
        """Extract features from single crop"""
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

    def compute_similarity_gpu(self, features1, features2, mode="cls"):
        """GPU-accelerated similarity computation"""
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


class TemporalFeatureBank:
    """Lightweight temporal feature storage"""

    def __init__(self, max_size=10):
        self.features = deque(maxlen=max_size)
        self.weights = deque(maxlen=max_size)

    def add(self, features, confidence=1.0):
        self.features.append(features)
        self.weights.append(confidence)

    def get_representative_features(self):
        if not self.features:
            return None
        return self.features[-1]

    def clear(self):
        self.features.clear()
        self.weights.clear()


class PIDController:
    """PID Controller for smooth control"""

    def __init__(
        self, kp=0.1, ki=0.01, kd=0.05, windup_guard=20.0, output_limits=(-1.0, 1.0)
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.previous_error = 0
        self.integral = 0
        self.last_time = time.time()
        self.windup_guard = windup_guard
        self.output_limits = output_limits
        self.errors_history = deque(maxlen=50)

    def compute(self, setpoint, process_variable):
        current_time = time.time()
        delta_time = current_time - self.last_time
        if delta_time <= 0:
            delta_time = 0.001

        error = setpoint - process_variable
        self.errors_history.append(error)

        self.integral += error * delta_time
        self.integral = np.clip(self.integral, -self.windup_guard, self.windup_guard)

        derivative = (error - self.previous_error) / delta_time if delta_time > 0 else 0

        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)
        output = np.clip(output, self.output_limits[0], self.output_limits[1])

        self.previous_error = error
        self.last_time = current_time

        return output

    def reset(self):
        self.previous_error = 0
        self.integral = 0
        self.last_time = time.time()
        self.errors_history.clear()

    def tune(self, kp=None, ki=None, kd=None):
        if kp is not None:
            self.kp = kp
        if ki is not None:
            self.ki = ki
        if kd is not None:
            self.kd = kd
        self.reset()


class AdvancedObjectTracker:
    """
    Advanced tracker with DINOv2, Depth Estimation, and PID control
    """

    def __init__(
        self,
        model_path="yolo11n.pt",
        conf_threshold=0.7,
        use_dinov2=True,
        use_depth=True,
        depth_model="midas",
        feature_threshold=0.7,
        target_class=None,
        similarity_mode="cls",
        update_interval=3,
        depth_interval=5,
    ):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.target_class = target_class

        # DINOv2 setup
        self.use_dinov2 = use_dinov2
        self.feature_extractor = FastDINOv2FeatureExtractor() if use_dinov2 else None
        self.feature_threshold = feature_threshold
        self.similarity_mode = similarity_mode

        # Depth estimation setup
        self.use_depth = use_depth
        self.depth_estimator = (
            DepthEstimator(model_type=depth_model) if use_depth else None
        )
        self.depth_interval = depth_interval
        self.current_depth_map = None

        # Update intervals
        self.update_interval = update_interval
        self.frame_count = 0

        # Feature management
        self.feature_bank = TemporalFeatureBank(max_size=10)

        # Target tracking
        self.image_center_x = None
        self.image_center_y = None
        self.current_track_id = None
        self.target_features = None
        self.target_position = None
        self.target_depth_history = deque(maxlen=20)

        # PID controllers (X, Y for position, Z for depth-based distance)
        self.pid_x = PIDController(kp=0.1, ki=0.01, kd=0.05)
        self.pid_y = PIDController(kp=0.1, ki=0.01, kd=0.05)
        self.pid_z = PIDController(kp=0.05, ki=0.005, kd=0.02)

        # Tracking history
        self.tracked_positions = deque(maxlen=30)
        self.lost_track_counter = 0
        self.max_lost_frames = 15

        # Performance metrics
        self.feature_similarities = deque(maxlen=50)
        self.tracking_confidence = deque(maxlen=50)

        # FPS tracking
        self.fps_history = deque(maxlen=30)
        self.last_time = time.time()

    def setup_image_size(self, frame):
        h, w = frame.shape[:2]
        self.image_center_x = w // 2
        self.image_center_y = h // 2

    def detect_objects(self, frame):
        results = self.model.track(
            frame, persist=True, verbose=False, conf=self.conf_threshold
        )
        return results[0]

    def extract_crop(self, frame, box):
        """Extract image crop"""
        xyxy = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = map(int, xyxy)

        h, w = frame.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return None

        return frame[y1:y2, x1:x2]

    def should_update_features(self):
        """Throttle feature updates"""
        return self.frame_count % self.update_interval == 0

    def should_update_depth(self):
        """Throttle depth updates"""
        return self.frame_count % self.depth_interval == 0

    def update_depth_map(self, frame):
        """Update depth map for frame"""
        if not self.use_depth or not self.should_update_depth():
            return

        self.current_depth_map = self.depth_estimator.estimate_depth(
            frame, use_cache=True
        )

    def get_target_depth(self, box):
        """Get depth estimate for target"""
        if not self.use_depth or self.current_depth_map is None:
            return None, None, None

        xyxy = box.xyxy.cpu().numpy()[0]
        mean_depth, median_depth, min_depth = self.depth_estimator.get_object_depth(
            self.current_depth_map, xyxy
        )

        if mean_depth is not None:
            self.target_depth_history.append(median_depth)

        return mean_depth, median_depth, min_depth

    def update_target_features(self, frame, box):
        """Update target features (throttled)"""
        if not self.use_dinov2 or not self.should_update_features():
            return

        crop = self.extract_crop(frame, box)
        if crop is not None:
            features = self.feature_extractor.extract_features(crop)
            if features is not None:
                self.target_features = features
                self.feature_bank.add(features, float(box.conf.item()))

    def select_target_with_features(self, frame, results):
        """Feature-based target selection"""
        if self.current_track_id is not None and results.boxes.id is not None:
            track_ids = results.boxes.id.int().cpu().tolist()
            if self.current_track_id in track_ids:
                idx = track_ids.index(self.current_track_id)
                box = results.boxes[idx]

                if (
                    self.use_dinov2
                    and self.target_features is not None
                    and self.should_update_features()
                ):
                    crop = self.extract_crop(frame, box)
                    if crop is not None:
                        current_features = self.feature_extractor.extract_features(crop)
                        similarity = self.feature_extractor.compute_similarity_gpu(
                            self.target_features,
                            current_features,
                            mode=self.similarity_mode,
                        )
                        self.feature_similarities.append(similarity)

                        if similarity < self.feature_threshold:
                            print(
                                f"⚠ Low similarity ({similarity:.3f}), re-identifying..."
                            )
                            return self._reidentify_target(frame, results)

                self.lost_track_counter = 0
                return box

        if self.use_dinov2 and self.target_features is not None:
            return self._reidentify_target(frame, results)

        return self._select_by_confidence(results)

    def _select_by_confidence(self, results):
        """Confidence-based selection"""
        if len(results.boxes) == 0:
            return None

        best_idx = 0
        best_conf = 0

        for i, box in enumerate(results.boxes):
            if self.target_class is not None:
                cls = int(box.cls.item())
                if cls != self.target_class:
                    continue

            conf = float(box.conf.item())
            if conf > best_conf:
                best_conf = conf
                best_idx = i

        selected_box = results.boxes[best_idx]
        if results.boxes.id is not None:
            self.current_track_id = int(selected_box.id.item())

        return selected_box

    def _reidentify_target(self, frame, results):
        """Batch re-identification"""
        if len(results.boxes) == 0:
            return None

        crops = []
        boxes_list = []

        for box in results.boxes:
            if self.target_class is not None:
                cls = int(box.cls.item())
                if cls != self.target_class:
                    continue

            crop = self.extract_crop(frame, box)
            if crop is not None:
                crops.append(crop)
                boxes_list.append(box)

        if not crops:
            return None

        features_list = self.feature_extractor.extract_features_batch(crops)

        if features_list is None:
            return None

        best_box = None
        best_score = -1

        for box, features in zip(boxes_list, features_list):
            similarity = self.feature_extractor.compute_similarity_gpu(
                self.target_features, features, mode=self.similarity_mode
            )
            conf = float(box.conf.item())
            combined_score = 0.7 * similarity + 0.3 * conf

            if combined_score > best_score:
                best_score = combined_score
                best_box = box

        if best_box is not None and best_score > 0.5:
            if results.boxes.id is not None:
                self.current_track_id = int(best_box.id.item())
            print(f"✓ Re-identified: score={best_score:.3f}")
            return best_box

        return None

    def select_target(self, frame, results):
        """Main selection logic"""
        if self.use_dinov2:
            box = self.select_target_with_features(frame, results)
        else:
            box = self._select_by_confidence(results)

        if box is None:
            self.lost_track_counter += 1
        else:
            xyxy = box.xyxy.cpu().numpy()[0]
            center_x = (xyxy[0] + xyxy[2]) / 2
            center_y = (xyxy[1] + xyxy[3]) / 2
            self.target_position = (center_x, center_y)

            self.update_target_features(frame, box)
            self.lost_track_counter = 0

            if self.current_track_id is None and results.boxes.id is not None:
                self.current_track_id = int(box.id.item())

        return box

    def compute_control_signals(self, box):
        """Compute PID control signals"""
        if box is None:
            return None, None, None

        xyxy = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = xyxy

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        self.tracked_positions.append((center_x, center_y))

        control_x = self.pid_x.compute(self.image_center_x, center_x)
        control_y = self.pid_y.compute(self.image_center_y, center_y)

        # Z control based on depth if available
        if self.use_depth and len(self.target_depth_history) > 0:
            # Use median depth for stability
            current_depth = np.median(list(self.target_depth_history))

            # For MiDaS: lower values = closer (inverse depth)
            # For ZoeDepth: higher values = further (metric depth)
            if self.depth_estimator.model_type == "midas":
                desired_depth = 50  # MiDaS relative scale
            else:
                desired_depth = 3.0  # ZoeDepth meters

            control_z = self.pid_z.compute(desired_depth, current_depth)
        else:
            # Fallback to size-based control
            width = x2 - x1
            height = y2 - y1
            target_size = math.sqrt(width * height)
            desired_size = 200
            control_z = self.pid_z.compute(desired_size, target_size)

        return control_x, control_y, control_z

    def update_fps(self):
        """Calculate FPS"""
        current_time = time.time()
        fps = 1.0 / (current_time - self.last_time + 1e-6)
        self.fps_history.append(fps)
        self.last_time = current_time
        return fps

    def visualize_tracking(
        self, frame, box, control_x, control_y, control_z, show_depth=True
    ):
        """Visualize tracking with depth overlay"""
        result = frame.copy()

        # FPS display
        fps = self.update_fps()
        avg_fps = np.mean(list(self.fps_history))
        cv2.putText(
            result,
            f"FPS: {fps:.1f} (avg: {avg_fps:.1f})",
            (frame.shape[1] - 250, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        # Depth visualization
        if show_depth and self.use_depth and self.current_depth_map is not None:
            # Create small depth overlay
            depth_viz = self.depth_estimator.visualize_depth_map(self.current_depth_map)
            depth_small = cv2.resize(
                depth_viz, (frame.shape[1] // 4, frame.shape[0] // 4)
            )

            # Place in corner
            y_end = depth_small.shape[0]
            x_end = depth_small.shape[1]
            result[0:y_end, 0:x_end] = cv2.addWeighted(
                result[0:y_end, 0:x_end], 0.5, depth_small, 0.5, 0
            )

            cv2.putText(
                result,
                "Depth Map",
                (10, depth_small.shape[0] + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

        if box is None:
            if self.lost_track_counter > 0:
                cv2.putText(
                    result,
                    f"LOST TRACK ({self.lost_track_counter} frames)",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )
            return result

        # Draw bounding box
        xyxy = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = map(int, xyxy)

        box_color = (0, 255, 0)
        if self.use_dinov2 and len(self.feature_similarities) > 0:
            recent_sim = self.feature_similarities[-1]
            if recent_sim < self.feature_threshold:
                box_color = (0, 165, 255)

        cv2.rectangle(result, (x1, y1), (x2, y2), box_color, 3)

        # Get depth information
        if self.use_depth and self.current_depth_map is not None:
            mean_depth, median_depth, min_depth = self.get_target_depth(box)

            if median_depth is not None:
                if self.depth_estimator.model_type == "zoedepth":
                    depth_text = f"Depth: {median_depth:.2f}m"
                else:
                    depth_text = f"Depth: {median_depth:.1f} (rel)"

                # Draw depth indicator on bounding box
                cv2.putText(
                    result,
                    depth_text,
                    (x1, y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 255),
                    2,
                )

        # Draw center and trajectory
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        cv2.circle(result, (center_x, center_y), 5, (0, 0, 255), -1)

        cv2.line(
            result,
            (self.image_center_x, self.image_center_y),
            (center_x, center_y),
            (255, 0, 0),
            2,
        )

        # Draw trajectory
        for i in range(1, len(self.tracked_positions)):
            prev_pos = self.tracked_positions[i - 1]
            curr_pos = self.tracked_positions[i]
            cv2.line(
                result,
                (int(prev_pos[0]), int(prev_pos[1])),
                (int(curr_pos[0]), int(curr_pos[1])),
                (0, 255, 255),
                2,
            )

        # Draw control arrows
        arrow_length = 100
        x_end = self.image_center_x + int(control_x * arrow_length)
        y_end = self.image_center_y + int(control_y * arrow_length)

        cv2.arrowedLine(
            result,
            (self.image_center_x, self.image_center_y),
            (x_end, self.image_center_y),
            (255, 0, 0),
            3,
        )
        cv2.arrowedLine(
            result,
            (self.image_center_x, self.image_center_y),
            (self.image_center_x, y_end),
            (0, 255, 0),
            3,
        )

        # Display info panel
        y_offset = 90
        info_bg_height = 150
        cv2.rectangle(
            result, (5, y_offset - 25), (300, y_offset + info_bg_height), (0, 0, 0), -1
        )
        cv2.rectangle(
            result,
            (5, y_offset - 25),
            (300, y_offset + info_bg_height),
            (255, 255, 255),
            2,
        )

        cv2.putText(
            result,
            f"Control X: {control_x:.2f}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 100, 0),
            1,
        )
        y_offset += 20
        cv2.putText(
            result,
            f"Control Y: {control_y:.2f}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 100),
            1,
        )
        y_offset += 20
        cv2.putText(
            result,
            f"Control Z: {control_z:.2f}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (100, 100, 255),
            1,
        )
        y_offset += 20

        # Feature similarity
        if self.use_dinov2 and len(self.feature_similarities) > 0:
            recent_sim = self.feature_similarities[-1]
            sim_color = (
                (0, 255, 0) if recent_sim > self.feature_threshold else (0, 165, 255)
            )
            cv2.putText(
                result,
                f"Similarity: {recent_sim:.3f}",
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                sim_color,
                1,
            )
            y_offset += 20

        # Depth info
        if self.use_depth and len(self.target_depth_history) > 0:
            avg_depth = np.mean(list(self.target_depth_history))
            if self.depth_estimator.model_type == "zoedepth":
                cv2.putText(
                    result,
                    f"Avg Depth: {avg_depth:.2f}m",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 255),
                    1,
                )
            else:
                cv2.putText(
                    result,
                    f"Avg Depth: {avg_depth:.1f}",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 255),
                    1,
                )
            y_offset += 20

        # Mode indicators
        mode_text = f"{self.similarity_mode.upper()}"
        if self.use_depth:
            mode_text += f" | {self.depth_estimator.model_type.upper()}"
        cv2.putText(
            result,
            mode_text,
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1,
        )
        y_offset += 20

        update_text = f"Feat:{self.update_interval} Depth:{self.depth_interval}"
        cv2.putText(
            result,
            update_text,
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1,
        )

        # Class and ID on bounding box
        if hasattr(box, "cls"):
            cls = int(box.cls.item())
            conf = float(box.conf.item())
            class_name = self.model.names[cls]
            label = f"{class_name} {conf:.2f}"

            # Label background
            (label_w, label_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                result, (x1, y1 - label_h - 10), (x1 + label_w + 10, y1), (0, 0, 0), -1
            )
            cv2.putText(
                result,
                label,
                (x1 + 5, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        if hasattr(box, "id") and box.id is not None:
            track_id = int(box.id.item())
            id_text = f"ID:{track_id}"
            cv2.putText(
                result,
                id_text,
                (x2 - 70, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

        return result

    def reset_tracking(self):
        """Reset tracking state"""
        self.tracked_positions.clear()
        self.current_track_id = None
        self.target_features = None
        self.target_position = None
        self.feature_similarities.clear()
        self.tracking_confidence.clear()
        self.target_depth_history.clear()
        self.lost_track_counter = 0
        self.frame_count = 0
        self.feature_bank.clear()

        if self.depth_estimator:
            self.depth_estimator.clear_cache()

        self.pid_x.reset()
        self.pid_y.reset()
        self.pid_z.reset()
        print("✓ Tracking reset")


def main():
    parser = argparse.ArgumentParser(
        description="Advanced tracking with DINOv2 + Depth"
    )
    parser.add_argument("--video", type=str, default=None, help="Path to input video")
    parser.add_argument("--webcam", action="store_true", help="Use webcam")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="YOLO model")
    parser.add_argument("--class-id", type=int, default=None, help="Target class ID")
    parser.add_argument("--conf", type=float, default=0.3, help="Detection confidence")

    # DINOv2 options
    parser.add_argument(
        "--use-dinov2",
        action="store_true",
        default=True,
        help="Use DINOv2 for feature matching",
    )
    parser.add_argument(
        "--feature-threshold",
        type=float,
        default=0.7,
        help="Feature similarity threshold",
    )
    parser.add_argument(
        "--similarity-mode",
        type=str,
        default="cls",
        choices=["cls", "patch", "multi"],
        help="Feature similarity mode",
    )
    parser.add_argument(
        "--update-interval", type=int, default=3, help="Feature update interval"
    )

    # Depth options
    parser.add_argument(
        "--use-depth", action="store_true", default=True, help="Use depth estimation"
    )
    parser.add_argument(
        "--depth-model",
        type=str,
        default="midas",
        choices=["midas", "zoedepth"],
        help="Depth model (midas=fast, zoedepth=accurate)",
    )
    parser.add_argument(
        "--depth-interval",
        type=int,
        default=5,
        help="Depth update interval (higher=faster)",
    )
    parser.add_argument(
        "--show-depth", action="store_true", default=True, help="Show depth map overlay"
    )

    # PID options
    parser.add_argument("--kp", type=float, default=0.1, help="Proportional gain")
    parser.add_argument("--ki", type=float, default=0.01, help="Integral gain")
    parser.add_argument("--kd", type=float, default=0.05, help="Derivative gain")

    parser.add_argument("--output", type=str, default=None, help="Output video path")
    args = parser.parse_args()

    # GPU check
    if torch.cuda.is_available():
        print("=" * 70)
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        print(f"✓ CUDA: {torch.version.cuda}")
        print(
            f"✓ Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
        )
        print("=" * 70)
    else:
        print("⚠ Warning: GPU not available, running on CPU")

    # Initialize tracker
    tracker = AdvancedObjectTracker(
        model_path=args.model,
        conf_threshold=args.conf,
        use_dinov2=args.use_dinov2,
        use_depth=args.use_depth,
        depth_model=args.depth_model,
        feature_threshold=args.feature_threshold,
        target_class=args.class_id,
        similarity_mode=args.similarity_mode,
        update_interval=args.update_interval,
        depth_interval=args.depth_interval,
    )

    # Tune PID
    tracker.pid_x.tune(kp=args.kp, ki=args.ki, kd=args.kd)
    tracker.pid_y.tune(kp=args.kp, ki=args.ki, kd=args.kd)
    tracker.pid_z.tune(kp=args.kp / 2, ki=args.ki / 2, kd=args.kd / 2)

    # Open video
    if args.webcam:
        cap = cv2.VideoCapture(0)
    elif args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        print("Error: Specify --video or --webcam")
        return

    if not cap.isOpened():
        print("Error: Could not open video source")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    tracker.setup_image_size(np.zeros((height, width, 3), dtype=np.uint8))

    # Output writer
    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    print("\n" + "=" * 70)
    print("🚀 Advanced Tracking: DINOv2 + Depth Estimation + PID")
    print("=" * 70)
    print(
        f"DINOv2: {'✓ ' + args.similarity_mode.upper() if args.use_dinov2 else '✗ Disabled'}"
    )
    print(
        f"Depth: {'✓ ' + args.depth_model.upper() if args.use_depth else '✗ Disabled'}"
    )
    print(f"Feature Update: Every {args.update_interval} frames")
    print(f"Depth Update: Every {args.depth_interval} frames")
    print(f"Optimizations: FP16, Batch Processing, Smart Caching")
    print("=" * 70)
    print("\nControls:")
    print("  'q' - Quit")
    print("  'r' - Reset tracking")
    print("  '+'/'-' - Adjust PID gains")
    print("  'm' - Cycle similarity mode")
    print("  'f'/'s' - Adjust feature update speed")
    print("  'd' - Toggle depth visualization")
    print("=" * 70 + "\n")

    # Performance tracking
    processing_times = deque(maxlen=100)
    show_depth_viz = args.show_depth

    try:
        while True:
            start_time = time.time()

            ret, frame = cap.read()
            if not ret:
                break

            tracker.frame_count += 1

            # Update depth map
            tracker.update_depth_map(frame)

            # Detect and track
            results = tracker.detect_objects(frame)
            target_box = tracker.select_target(frame, results)

            if target_box is not None:
                control_x, control_y, control_z = tracker.compute_control_signals(
                    target_box
                )
            else:
                control_x, control_y, control_z = 0, 0, 0

            # Visualize
            viz = tracker.visualize_tracking(
                frame,
                target_box,
                control_x,
                control_y,
                control_z,
                show_depth=show_depth_viz,
            )

            # Performance metrics
            processing_time = time.time() - start_time
            processing_times.append(processing_time)
            avg_processing_time = np.mean(list(processing_times))
            theoretical_fps = (
                1.0 / avg_processing_time if avg_processing_time > 0 else 0
            )

            cv2.putText(
                viz,
                f"Process: {processing_time * 1000:.0f}ms ({theoretical_fps:.1f} FPS)",
                (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
            )

            cv2.imshow("Advanced Tracking: DINOv2 + Depth", viz)

            if writer is not None:
                writer.write(viz)

            # Keyboard controls
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                tracker.reset_tracking()
            elif key == ord("+"):
                tracker.pid_x.tune(
                    kp=tracker.pid_x.kp * 1.1,
                    ki=tracker.pid_x.ki * 1.1,
                    kd=tracker.pid_x.kd * 1.1,
                )
                tracker.pid_y.tune(
                    kp=tracker.pid_y.kp * 1.1,
                    ki=tracker.pid_y.ki * 1.1,
                    kd=tracker.pid_y.kd * 1.1,
                )
                print(f"PID↑: Kp={tracker.pid_x.kp:.4f}")
            elif key == ord("-"):
                tracker.pid_x.tune(
                    kp=tracker.pid_x.kp * 0.9,
                    ki=tracker.pid_x.ki * 0.9,
                    kd=tracker.pid_x.kd * 0.9,
                )
                tracker.pid_y.tune(
                    kp=tracker.pid_y.kp * 0.9,
                    ki=tracker.pid_y.ki * 0.9,
                    kd=tracker.pid_y.kd * 0.9,
                )
                print(f"PID↓: Kp={tracker.pid_x.kp:.4f}")
            elif key == ord("m"):
                modes = ["cls", "patch", "multi"]
                idx = modes.index(tracker.similarity_mode)
                tracker.similarity_mode = modes[(idx + 1) % len(modes)]
                print(f"Mode: {tracker.similarity_mode.upper()}")
            elif key == ord("f"):
                tracker.update_interval = min(tracker.update_interval + 1, 10)
                print(f"Feature interval: {tracker.update_interval} (faster)")
            elif key == ord("s"):
                tracker.update_interval = max(tracker.update_interval - 1, 1)
                print(f"Feature interval: {tracker.update_interval} (more accurate)")
            elif key == ord("d"):
                show_depth_viz = not show_depth_viz
                print(f"Depth viz: {'ON' if show_depth_viz else 'OFF'}")

    except KeyboardInterrupt:
        print("\n✓ Interrupted by user")

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

        # Statistics
        print("\n" + "=" * 70)
        print("Session Statistics:")
        print("=" * 70)
        print(f"Total Frames: {tracker.frame_count}")
        if processing_times:
            avg_time = np.mean(list(processing_times))
            print(f"Avg Processing: {avg_time * 1000:.1f}ms")
            print(f"Avg FPS: {1.0 / avg_time:.1f}")
        if tracker.feature_similarities:
            avg_sim = np.mean(list(tracker.feature_similarities))
            print(f"Avg Similarity: {avg_sim:.3f}")
        if tracker.target_depth_history:
            avg_depth = np.mean(list(tracker.target_depth_history))
            if tracker.depth_estimator.model_type == "zoedepth":
                print(f"Avg Depth: {avg_depth:.2f}m")
            else:
                print(f"Avg Depth: {avg_depth:.1f} (relative)")
        print("=" * 70)
        print("✓ Session ended")


if __name__ == "__main__":
    main()
