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
    """Monocular depth estimation using MiDaS or ZoeDepth"""

    def __init__(
        self, model_type="midas", device="cuda" if torch.cuda.is_available() else "cpu"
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

    def get_object_depth(self, depth_map, bbox):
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
        depth_normalized = (depth_map - depth_map.min()) / (
            depth_map.max() - depth_map.min() + 1e-8
        )
        depth_normalized = (depth_normalized * 255).astype(np.uint8)
        return cv2.applyColorMap(depth_normalized, colormap)

    def clear_cache(self):
        self.depth_cache.clear()


class FastDINOv2FeatureExtractor:
    """GPU-optimized DINOv2"""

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
    def extract_features(self, image_crop):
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


class PIDController:
    """PID Controller"""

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
        self.errors_history = deque(maxlen=100)
        self.p_term = 0
        self.i_term = 0
        self.d_term = 0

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

        self.p_term = self.kp * error
        self.i_term = self.ki * self.integral
        self.d_term = self.kd * derivative

        output = self.p_term + self.i_term + self.d_term
        output = np.clip(output, self.output_limits[0], self.output_limits[1])

        self.previous_error = error
        self.last_time = current_time

        return output

    def reset(self):
        self.previous_error = 0
        self.integral = 0
        self.last_time = time.time()
        self.errors_history.clear()
        self.p_term = 0
        self.i_term = 0
        self.d_term = 0

    def tune(self, kp=None, ki=None, kd=None):
        if kp is not None:
            self.kp = kp
        if ki is not None:
            self.ki = ki
        if kd is not None:
            self.kd = kd
        self.reset()


class AdvancedObjectTracker:
    """Advanced tracker with comprehensive visualization"""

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
        role="front",
    ):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.target_class = target_class
        self.role = role  # "front" or "down"

        # YOLO runtime preferences and safe fallbacks
        self.yolo_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.yolo_fp16 = True if torch.cuda.is_available() else False
        # Note: do not pass unsupported kwargs (e.g., 'fuse') to Ultralytics predictor
        self.yolo_imgsz = 640  # will be overridden from CLI

        self.use_dinov2 = use_dinov2
        self.feature_extractor = FastDINOv2FeatureExtractor() if use_dinov2 else None
        self.feature_threshold = feature_threshold
        self.similarity_mode = similarity_mode

        self.use_depth = use_depth
        self.depth_estimator = (
            DepthEstimator(model_type=depth_model) if use_depth else None
        )
        self.depth_interval = depth_interval
        self.current_depth_map = None

        self.update_interval = update_interval
        self.frame_count = 0

        self.image_center_x = None
        self.image_center_y = None
        self.current_track_id = None
        self.target_features = None
        self.target_position = None
        self.target_depth_history = deque(maxlen=20)

        self.pid_x = PIDController(kp=0.1, ki=0.01, kd=0.05)
        self.pid_y = PIDController(kp=0.1, ki=0.01, kd=0.05)
        self.pid_z = PIDController(kp=0.05, ki=0.005, kd=0.02)

        self.tracked_positions = deque(maxlen=60)
        self.lost_track_counter = 0
        self.max_lost_frames = 15

        self.feature_similarities = deque(maxlen=100)
        self.tracking_confidence = deque(maxlen=100)

        self.fps_history = deque(maxlen=30)
        self.last_time = time.time()

        # Telemetry data
        self.control_history = {
            "x": deque(maxlen=200),
            "y": deque(maxlen=200),
            "z": deque(maxlen=200),
        }
        self.error_history = {
            "x": deque(maxlen=200),
            "y": deque(maxlen=200),
            "z": deque(maxlen=200),
        }
        self.distance_history = deque(maxlen=200)
        self.velocity_history = deque(maxlen=100)
        self.last_position = None
        self.last_position_time = time.time()

        self.pixel_to_meter_ratio = 0.005

        # Pure CV state and histories
        self.purecv_prev_gray = None
        self.cv_pose_history = {
            "yaw": deque(maxlen=200),
            "pitch": deque(maxlen=200),
            "roll": deque(maxlen=200),
            "heading": deque(maxlen=200),
        }
        self.flow_speed_history = deque(maxlen=200)
        self.line_angle_history = deque(maxlen=200)
        self.cumulative_heading_deg = 0.0

        # CUDA acceleration (optional)
        self.cuda_enabled = False
        self.cuda_gftt = None
        self.cuda_pyrLK = None
        self.cuda_canny = None
        try:
            if hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self.cuda_enabled = True
                # GoodFeaturesToTrack detector (CUDA)
                try:
                    self.cuda_gftt = cv2.cuda.createGoodFeaturesToTrackDetector(
                        cv2.CV_8UC1,
                        maxCorners=800,
                        qualityLevel=0.01,
                        minDistance=7,
                        blockSize=7,
                    )
                except Exception:
                    self.cuda_gftt = None
                # Sparse PyrLK Optical Flow (CUDA)
                try:
                    self.cuda_pyrLK = cv2.cuda.SparsePyrLKOpticalFlow_create(
                        winSize=(21, 21), maxLevel=3, iters=30
                    )
                except Exception:
                    self.cuda_pyrLK = None
                # Canny (CUDA)
                try:
                    self.cuda_canny = cv2.cuda.createCannyEdgeDetector(
                        50, 150, apertureSize=3, L2gradient=False
                    )
                except Exception:
                    self.cuda_canny = None
        except Exception:
            self.cuda_enabled = False

        # Downward-camera CV estimator state
        self.lk_tracks = []
        self.lk_track_len = 20
        self.lk_frame_idx = 0
        self.prev_gray_for_down = None
        self.heading_history_down = deque(maxlen=50)
        self.velocity_history_down = deque(maxlen=50)
        self.confidence_history_down = deque(maxlen=50)

        # Front-camera nav estimates
        self.heading_front_deg = None
        self.heading_front_conf = 0.0

    # ---------- Quaternion/Rotation helpers ----------
    def yaw_pitch_roll_to_quaternion(self, yaw_deg, pitch_deg=0.0, roll_deg=0.0):
        yaw = math.radians(yaw_deg)
        pitch = math.radians(pitch_deg)
        roll = math.radians(roll_deg)
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)
        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy
        return (qw, qx, qy, qz)

    def quaternion_to_yaw_deg(self, q):
        qw, qx, qy, qz = q
        # yaw (z-axis rotation)
        siny_cosp = 2 * (qw * qz + qx * qy)
        cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
        yaw = math.degrees(math.atan2(siny_cosp, cosy_cosp))
        return yaw

    def slerp_quaternion(self, q1, q2, t):
        qw1, qx1, qy1, qz1 = q1
        qw2, qx2, qy2, qz2 = q2
        dot = qw1 * qw2 + qx1 * qx2 + qy1 * qy2 + qz1 * qz2
        if dot < 0.0:
            qw2, qx2, qy2, qz2 = -qw2, -qx2, -qy2, -qz2
            dot = -dot
        if dot > 0.9995:
            qw = qw1 + t * (qw2 - qw1)
            qx = qx1 + t * (qx2 - qx1)
            qy = qy1 + t * (qy2 - qy1)
            qz = qz1 + t * (qz2 - qz1)
            norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) + 1e-9
            return (qw / norm, qx / norm, qy / norm, qz / norm)
        theta_0 = math.acos(max(min(dot, 1.0), -1.0))
        sin_theta_0 = math.sin(theta_0)
        theta = theta_0 * t
        sin_theta = math.sin(theta)
        s0 = math.cos(theta) - dot * sin_theta / (sin_theta_0 + 1e-9)
        s1 = sin_theta / (sin_theta_0 + 1e-9)
        qw = s0 * qw1 + s1 * qw2
        qx = s0 * qx1 + s1 * qx2
        qy = s0 * qy1 + s1 * qy2
        qz = s0 * qz1 + s1 * qz2
        return (qw, qx, qy, qz)

    def setup_image_size(self, frame):
        h, w = frame.shape[:2]
        self.image_center_x = w // 2
        self.image_center_y = h // 2

    def detect_objects(self, frame):
        try:
            results = self.model.track(
                frame,
                persist=True,
                verbose=False,
                conf=self.conf_threshold,
                device=self.yolo_device,
                half=self.yolo_fp16,
                imgsz=self.yolo_imgsz,
            )
            return results[0]
        except RuntimeError as e:
            msg = str(e)
            # Handle CUDA alloc/fuse failures gracefully by falling back
            if "CUBLAS_STATUS_ALLOC_FAILED" in msg or "CUDA out of memory" in msg:
                print("⚠ YOLO CUDA allocation failed. Falling back to CPU and disabling fusion/FP16.")
                self.yolo_device = "cpu"
                self.yolo_fp16 = False
                # Retry on CPU
                results = self.model.track(
                    frame,
                    persist=True,
                    verbose=False,
                    conf=self.conf_threshold,
                    device=self.yolo_device,
                    half=self.yolo_fp16,
                    imgsz=self.yolo_imgsz,
                )
                return results[0]
            raise

    def extract_crop(self, frame, box):
        xyxy = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = map(int, xyxy)
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2]

    def should_update_features(self):
        return self.frame_count % self.update_interval == 0

    def should_update_depth(self):
        return self.frame_count % self.depth_interval == 0

    def update_depth_map(self, frame):
        if not self.use_depth or not self.should_update_depth():
            return
        self.current_depth_map = self.depth_estimator.estimate_depth(
            frame, use_cache=True
        )

    def get_target_depth(self, box):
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
        if not self.use_dinov2 or not self.should_update_features():
            return

        crop = self.extract_crop(frame, box)
        if crop is not None:
            features = self.feature_extractor.extract_features(crop)
            if features is not None:
                self.target_features = features

    def select_target(self, frame, results):
        # Simple selection for now
        if len(results.boxes) == 0:
            self.lost_track_counter += 1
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

        box = results.boxes[best_idx]

        if results.boxes.id is not None:
            self.current_track_id = int(box.id.item())

        xyxy = box.xyxy.cpu().numpy()[0]
        center_x = (xyxy[0] + xyxy[2]) / 2
        center_y = (xyxy[1] + xyxy[3]) / 2
        self.target_position = (center_x, center_y)

        self.update_target_features(frame, box)
        self.lost_track_counter = 0

        return box

    def estimate_distance_meters(self, box):
        if self.use_depth and len(self.target_depth_history) > 0:
            depth = np.median(list(self.target_depth_history))
            if self.depth_estimator.model_type == "zoedepth":
                return depth
            else:
                return max(0.5, min(10.0, 100.0 / (depth + 1)))
        else:
            xyxy = box.xyxy.cpu().numpy()[0]
            height = xyxy[3] - xyxy[1]
            if height > 0:
                distance = (1.7 * 500) / height
                return max(0.5, min(15.0, distance))
            return None

    def estimate_velocity(self, current_position):
        if self.last_position is None:
            self.last_position = current_position
            self.last_position_time = time.time()
            return 0.0, 0.0, 0.0

        current_time = time.time()
        dt = current_time - self.last_position_time

        if dt <= 0:
            return 0.0, 0.0, 0.0

        dx = current_position[0] - self.last_position[0]
        dy = current_position[1] - self.last_position[1]

        vx = self.pixel_to_meter_ratio * dx / dt
        vy = self.pixel_to_meter_ratio * dy / dt
        speed = math.sqrt(vx**2 + vy**2)

        self.last_position = current_position
        self.last_position_time = current_time

        return vx, vy, speed

    def compute_control_signals(self, box):
        if box is None:
            # Keep graphs alive with zeros when no detection
            self.control_history["x"].append(0.0)
            self.control_history["y"].append(0.0)
            self.control_history["z"].append(0.0)
            self.error_history["x"].append(0.0)
            self.error_history["y"].append(0.0)
            self.error_history["z"].append(0.0)
            return None, None, None

        xyxy = box.xyxy.cpu().numpy()[0]
        center_x = (xyxy[0] + xyxy[2]) / 2
        center_y = (xyxy[1] + xyxy[3]) / 2

        self.tracked_positions.append((center_x, center_y))

        control_x = self.pid_x.compute(self.image_center_x, center_x)
        control_y = self.pid_y.compute(self.image_center_y, center_y)

        if self.use_depth and len(self.target_depth_history) > 0:
            current_depth = np.median(list(self.target_depth_history))
            desired_depth = 50 if self.depth_estimator.model_type == "midas" else 3.0
            control_z = self.pid_z.compute(desired_depth, current_depth)
        else:
            width = xyxy[2] - xyxy[0]
            height = xyxy[3] - xyxy[1]
            target_size = math.sqrt(width * height)
            control_z = self.pid_z.compute(200, target_size)

        # Store history
        self.control_history["x"].append(control_x)
        self.control_history["y"].append(control_y)
        self.control_history["z"].append(control_z)

        self.error_history["x"].append(
            self.pid_x.previous_error * self.pixel_to_meter_ratio
        )
        self.error_history["y"].append(
            self.pid_y.previous_error * self.pixel_to_meter_ratio
        )
        self.error_history["z"].append(self.pid_z.previous_error * 0.1)

        return control_x, control_y, control_z

    def update_fps(self):
        current_time = time.time()
        fps = 1.0 / (current_time - self.last_time + 1e-6)
        self.fps_history.append(fps)
        self.last_time = current_time
        return fps

    def draw_mini_graph(self, width, height, data, color, title, y_range=None):
        """Draw a mini line graph"""
        graph = np.ones((height, width, 3), dtype=np.uint8) * 30

        if len(data) < 2:
            cv2.putText(
                graph, title, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1
            )
            return graph

        # Title
        cv2.putText(
            graph, title, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1
        )

        # Borders
        margin = 5
        cv2.rectangle(
            graph, (margin, 20), (width - margin, height - margin), (80, 80, 80), 1
        )

        # Plot area
        plot_height = height - 25 - margin
        plot_width = width - 2 * margin

        data_list = list(data)

        if y_range is None:
            y_min, y_max = min(data_list), max(data_list)
            y_range_val = max(abs(y_min), abs(y_max), 0.1)
            y_min, y_max = -y_range_val, y_range_val
        else:
            y_min, y_max = y_range

        # Zero line
        if y_min < 0 < y_max:
            zero_y = 20 + int((1 - (0 - y_min) / (y_max - y_min)) * plot_height)
            cv2.line(graph, (margin, zero_y), (width - margin, zero_y), (60, 60, 60), 1)

        # Plot data
        points = []
        for i, value in enumerate(data_list):
            x = margin + int((i / max(len(data_list) - 1, 1)) * plot_width)
            normalized = (value - y_min) / (y_max - y_min + 1e-8)
            normalized = max(0, min(1, normalized))
            y = 20 + int((1 - normalized) * plot_height)
            points.append((x, y))

        for i in range(1, len(points)):
            cv2.line(graph, points[i - 1], points[i], color, 1, cv2.LINE_AA)

        # Current value
        if len(data_list) > 0:
            curr_val = data_list[-1]
            cv2.putText(
                graph,
                f"{curr_val:+.2f}",
                (width - 55, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1,
            )

        return graph

    def create_side_panel(self, frame_height):
        """Create right-side panel with multiple graphs"""
        panel_width = 280
        panel = np.ones((frame_height, panel_width, 3), dtype=np.uint8) * 20

        graph_height = 100
        y_offset = 10

        # Control X graph
        graph_x = self.draw_mini_graph(
            panel_width - 20,
            graph_height,
            self.control_history["x"],
            (0, 100, 255),
            "Control X",
            (-1.2, 1.2),
        )
        panel[y_offset : y_offset + graph_height, 10 : 10 + panel_width - 20] = graph_x
        y_offset += graph_height + 15

        # Control Y graph
        graph_y = self.draw_mini_graph(
            panel_width - 20,
            graph_height,
            self.control_history["y"],
            (0, 255, 100),
            "Control Y",
            (-1.2, 1.2),
        )
        panel[y_offset : y_offset + graph_height, 10 : 10 + panel_width - 20] = graph_y
        y_offset += graph_height + 15

        # Control Z graph
        graph_z = self.draw_mini_graph(
            panel_width - 20,
            graph_height,
            self.control_history["z"],
            (255, 100, 0),
            "Control Z",
            (-1.2, 1.2),
        )
        panel[y_offset : y_offset + graph_height, 10 : 10 + panel_width - 20] = graph_z
        y_offset += graph_height + 15

        # Distance graph
        if len(self.distance_history) > 0:
            graph_dist = self.draw_mini_graph(
                panel_width - 20,
                graph_height,
                self.distance_history,
                (100, 200, 255),
                "Distance (m)",
                (0, 10),
            )
            panel[y_offset : y_offset + graph_height, 10 : 10 + panel_width - 20] = (
                graph_dist
            )
            y_offset += graph_height + 15

        # PID Components visualization
        if y_offset < frame_height - 150:
            pid_viz = self.draw_pid_components(panel_width - 20, 120)
            panel[y_offset : y_offset + 120, 10 : 10 + panel_width - 20] = pid_viz

        return panel

    def draw_pid_components(self, width, height):
        """Visualize PID P, I, D components"""
        panel = np.ones((height, width, 3), dtype=np.uint8) * 30

        cv2.putText(
            panel,
            "PID Components",
            (5, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )

        y_offset = 30
        bar_height = 15
        max_width = width - 100

        # X-axis PID
        p_val = abs(self.pid_x.p_term)
        i_val = abs(self.pid_x.i_term)
        d_val = abs(self.pid_x.d_term)

        max_val = max(p_val, i_val, d_val, 0.1)

        cv2.putText(
            panel,
            "P:",
            (5, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
        )
        p_width = int((p_val / max_val) * max_width)
        cv2.rectangle(
            panel, (25, y_offset - 10), (25 + p_width, y_offset), (0, 255, 0), -1
        )
        cv2.putText(
            panel,
            f"{self.pid_x.p_term:+.3f}",
            (width - 65, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (200, 200, 200),
            1,
        )

        y_offset += 20
        cv2.putText(
            panel,
            "I:",
            (5, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
        )
        i_width = int((i_val / max_val) * max_width)
        cv2.rectangle(
            panel, (25, y_offset - 10), (25 + i_width, y_offset), (0, 150, 255), -1
        )
        cv2.putText(
            panel,
            f"{self.pid_x.i_term:+.3f}",
            (width - 65, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (200, 200, 200),
            1,
        )

        y_offset += 20
        cv2.putText(
            panel,
            "D:",
            (5, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
        )
        d_width = int((d_val / max_val) * max_width)
        cv2.rectangle(
            panel, (25, y_offset - 10), (25 + d_width, y_offset), (255, 0, 150), -1
        )
        cv2.putText(
            panel,
            f"{self.pid_x.d_term:+.3f}",
            (width - 65, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (200, 200, 200),
            1,
        )

        y_offset += 25
        cv2.line(panel, (5, y_offset), (width - 5, y_offset), (80, 80, 80), 1)
        y_offset += 15

        # Total output
        total_output = self.pid_x.p_term + self.pid_x.i_term + self.pid_x.d_term
        cv2.putText(
            panel,
            "Total:",
            (5, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            panel,
            f"{total_output:+.3f}",
            (width - 65, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 255),
            1,
        )

        return panel

    def create_bottom_panel(self, frame_width):
        """Create bottom panel with comprehensive graphs"""
        panel_height = 200
        panel = np.ones((panel_height, frame_width, 3), dtype=np.uint8) * 25

        # Divide into 3 sections
        section_width = frame_width // 3

        # Section 1: Error X, Y, Z
        error_panel = self.draw_stacked_errors(section_width, panel_height)
        panel[0:panel_height, 0:section_width] = error_panel

        # Section 2: Control signals combined
        control_panel = self.draw_combined_control(section_width, panel_height)
        panel[0:panel_height, section_width : 2 * section_width] = control_panel

        # Section 3: Metrics and stats
        remaining_width = frame_width - 2 * section_width
        stats_panel = self.draw_stats_panel(remaining_width, panel_height)
        panel[0:panel_height, 2 * section_width : frame_width] = stats_panel

        # Draw section dividers
        cv2.line(
            panel, (section_width, 0), (section_width, panel_height), (60, 60, 60), 2
        )
        cv2.line(
            panel,
            (2 * section_width, 0),
            (2 * section_width, panel_height),
            (60, 60, 60),
            2,
        )

        return panel

    def compute_affine_from_flow(self, prev_gray, gray):
        """Estimate in-plane rotation (yaw) and translation from feature flow"""
        try:
            if (
                self.cuda_enabled
                and self.cuda_gftt is not None
                and self.cuda_pyrLK is not None
            ):
                gpu_prev = cv2.cuda_GpuMat()
                gpu_curr = cv2.cuda_GpuMat()
                gpu_prev.upload(prev_gray)
                gpu_curr.upload(gray)
                # Detect features on GPU
                kp = self.cuda_gftt.detect(gpu_prev)
                if kp is None or len(kp) == 0:
                    return 0.0, 0.0, 0.0, 0
                p0 = cv2.cuda_GpuMat(np.float32(kp).reshape(-1, 1, 2))
                # Track with GPU PyrLK
                p1, st, err = self.cuda_pyrLK.calc(gpu_prev, gpu_curr, p0, None)
                p0 = p0.download()
                p1 = p1.download() if p1 is not None else None
                st = st.download() if st is not None else None
            else:
                p0 = cv2.goodFeaturesToTrack(
                    prev_gray,
                    maxCorners=500,
                    qualityLevel=0.01,
                    minDistance=7,
                    blockSize=7,
                )
                if p0 is None:
                    return 0.0, 0.0, 0.0, 0
                p1, st, err = cv2.calcOpticalFlowPyrLK(
                    prev_gray,
                    gray,
                    p0,
                    None,
                    winSize=(21, 21),
                    maxLevel=3,
                    criteria=(
                        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                        30,
                        0.01,
                    ),
                )
            if p0 is None:
                return 0.0, 0.0, 0.0, 0
            if p1 is None or st is None:
                return 0.0, 0.0, 0.0, 0
            good_p0 = p0[st.flatten() == 1]
            good_p1 = p1[st.flatten() == 1]
            if len(good_p0) < 10:
                return 0.0, 0.0, 0.0, 0
            M, inliers = cv2.estimateAffine2D(
                good_p0, good_p1, ransacReprojThreshold=3.0, confidence=0.99
            )
            if M is None:
                return 0.0, 0.0, 0.0, 0
            a00, a01 = M[0, 0], M[0, 1]
            # In-plane rotation (radians). For small angles, yaw ~ atan2(a01, a00) with sign convention.
            yaw_rad = math.atan2(a01, a00)
            tx, ty = M[0, 2], M[1, 2]
            inl = int(inliers.sum()) if inliers is not None else len(good_p0)
            return yaw_rad, tx, ty, inl
        except Exception:
            return 0.0, 0.0, 0.0, 0

    def analyze_lines(self, gray):
        """Find dominant line orientation using Hough transform"""
        if self.cuda_enabled and self.cuda_canny is not None:
            gpu_img = cv2.cuda_GpuMat()
            gpu_img.upload(gray)
            gpu_edges = self.cuda_canny.detect(gpu_img)
            edges = gpu_edges.download()
        else:
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=60, minLineLength=40, maxLineGap=10
        )
        if lines is None:
            return None, []
        angles = []
        segs = []
        for l in lines:
            x1, y1, x2, y2 = l[0]
            angle = math.degrees(math.atan2((y2 - y1), (x2 - x1)))
            angles.append(angle)
            segs.append((x1, y1, x2, y2))
        if len(angles) == 0:
            return None, segs
        # Normalize angle to [-90, 90] for roll-like cue
        angles = [((a + 90) % 180) - 90 for a in angles]
        dominant = float(np.median(angles))
        return dominant, segs

    def render_pure_cv_view(self, frame, camera_hint="front"):
        """Compute and draw pure-CV navigational cues on a copy of frame"""
        view = frame.copy()
        h, w = view.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # Optical flow and affine rotation (yaw delta)
        yaw_deg = 0.0
        flow_speed = 0.0
        inliers = 0
        if self.purecv_prev_gray is not None:
            yaw_rad, tx, ty, inliers = self.compute_affine_from_flow(
                self.purecv_prev_gray, gray_blur
            )
            yaw_deg = math.degrees(yaw_rad)
            self.cumulative_heading_deg += yaw_deg
            # Sparse flow for visualization
            if (
                self.cuda_enabled
                and self.cuda_gftt is not None
                and self.cuda_pyrLK is not None
            ):
                try:
                    gpu_prev = cv2.cuda_GpuMat()
                    gpu_curr = cv2.cuda_GpuMat()
                    gpu_prev.upload(self.purecv_prev_gray)
                    gpu_curr.upload(gray_blur)
                    kp = self.cuda_gftt.detect(gpu_prev)
                    if kp is not None and len(kp) > 0:
                        p0_gpu = cv2.cuda_GpuMat(np.float32(kp).reshape(-1, 1, 2))
                        p1_gpu, st_gpu, err_gpu = self.cuda_pyrLK.calc(
                            gpu_prev, gpu_curr, p0_gpu, None
                        )
                        p0 = p0_gpu.download()
                        p1 = p1_gpu.download()
                        st = st_gpu.download()
                    else:
                        p0, p1, st = None, None, None
                except Exception:
                    p0, p1, st = None, None, None
            else:
                p0 = cv2.goodFeaturesToTrack(
                    self.purecv_prev_gray,
                    maxCorners=200,
                    qualityLevel=0.02,
                    minDistance=9,
                    blockSize=7,
                )
                if p0 is not None:
                    p1, st, err = cv2.calcOpticalFlowPyrLK(
                        self.purecv_prev_gray, gray_blur, p0, None
                    )
            if p0 is not None:
                if (
                    self.cuda_enabled
                    and self.cuda_pyrLK is not None
                    and p1 is not None
                    and st is not None
                ) or (not self.cuda_enabled and p1 is not None and st is not None):
                    good0 = p0[st.flatten() == 1]
                    good1 = p1[st.flatten() == 1]
                    flows = good1 - good0
                    mags = np.linalg.norm(flows, axis=1)
                    if mags.size > 0:
                        flow_speed = float(np.median(mags))
                    # Draw a small subset
                    step = max(1, len(good0) // 100)
                    for i in range(0, len(good0), step):
                        x0, y0 = good0[i].ravel().astype(int)
                        x1, y1 = good1[i].ravel().astype(int)
                        cv2.arrowedLine(
                            view, (x0, y0), (x1, y1), (255, 0, 0), 1, tipLength=0.3
                        )
        self.purecv_prev_gray = gray_blur

        # Line analysis for roll/heading cues (front preferred)
        dom_angle, segs = self.analyze_lines(gray_blur)
        if segs:
            step = max(1, len(segs) // 100)
            for i in range(0, len(segs), step):
                x1, y1, x2, y2 = segs[i]
                cv2.line(view, (x1, y1), (x2, y2), (0, 255, 255), 1, cv2.LINE_AA)

        # Update histories
        self.cv_pose_history["yaw"].append(yaw_deg)
        # Simple proxies: front lines -> roll; downward flow rotation -> heading proxy
        roll_deg = float(dom_angle) if dom_angle is not None else 0.0
        self.cv_pose_history["roll"].append(roll_deg)
        if camera_hint == "down":
            self.cv_pose_history["heading"].append(self.cumulative_heading_deg)
        else:
            # For front, use cumulative heading too but lower trust
            self.cv_pose_history["heading"].append(self.cumulative_heading_deg)
        # Pitch is difficult from monocular without horizon; keep zero as placeholder
        self.cv_pose_history["pitch"].append(0.0)
        self.flow_speed_history.append(flow_speed)
        if dom_angle is not None:
            self.line_angle_history.append(dom_angle)

        # Role-specific heading estimates
        if self.role == "front":
            # Use negative dominant line angle as instantaneous front heading proxy
            if dom_angle is not None:
                self.heading_front_deg = -dom_angle
                # Confidence based on number of lines and consistency (std of angles)
                self.heading_front_conf = min(1.0, max(0.1, (len(segs) if segs else 0) / 100.0))
        else:
            # Down camera: combine LK + Farneback + block match (fast approximation here using Farneback only for runtime)
            if self.prev_gray_for_down is not None:
                flow = cv2.calcOpticalFlowFarneback(self.prev_gray_for_down, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mag = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
                ang = np.arctan2(flow[:, :, 1], flow[:, :, 0]) * 180.0 / np.pi
                thr = np.percentile(mag, 75)
                mask = mag > thr
                if np.any(mask):
                    x_comp = np.cos(np.deg2rad(ang[mask])) * mag[mask]
                    y_comp = np.sin(np.deg2rad(ang[mask])) * mag[mask]
                    avg_x = float(np.mean(x_comp))
                    avg_y = float(np.mean(y_comp))
                    heading_down = math.degrees(math.atan2(-avg_y, -avg_x))
                    vel = math.sqrt(avg_x**2 + avg_y**2)
                    conf = float(np.mean(mag[mask]) / (np.max(mag) + 1e-9))
                    self.heading_history_down.append(heading_down)
                    self.velocity_history_down.append(vel)
                    self.confidence_history_down.append(conf)
            self.prev_gray_for_down = gray.copy()

        # Overlay UI
        overlay_w = 240
        overlay_h = 120
        overlay = np.zeros((overlay_h, overlay_w, 3), dtype=np.uint8)
        cv2.rectangle(overlay, (0, 0), (overlay_w - 1, overlay_h - 1), (80, 80, 80), 1)
        cv2.putText(
            overlay,
            f"Pure CV ({camera_hint})",
            (8, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            overlay,
            f"Yaw d: {yaw_deg:+.2f} deg",
            (8, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 200, 255),
            1,
        )
        cv2.putText(
            overlay,
            f"Heading: {self.cumulative_heading_deg:+.1f} deg",
            (8, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 200),
            1,
        )
        cv2.putText(
            overlay,
            f"Roll: {roll_deg:+.1f} deg",
            (8, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 255, 0),
            1,
        )
        cv2.putText(
            overlay,
            f"Flow: {flow_speed:.2f} px",
            (8, 98),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 200, 0),
            1,
        )
        # Blend onto view
        y0, x0 = 10, 10
        roi = view[y0 : y0 + overlay_h, x0 : x0 + overlay_w]
        if roi.shape[:2] == overlay.shape[:2]:
            blended = cv2.addWeighted(roi, 0.6, overlay, 0.8, 0)
            view[y0 : y0 + overlay_h, x0 : x0 + overlay_w] = blended

        # Draw a small compass for heading
        cx, cy, r = w - 60, 60, 40
        cv2.circle(view, (cx, cy), r, (200, 200, 200), 1)
        heading_rad = math.radians(self.cumulative_heading_deg)
        ex = int(cx + r * math.cos(heading_rad))
        ey = int(cy - r * math.sin(heading_rad))
        cv2.line(view, (cx, cy), (ex, ey), (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(
            view,
            "N",
            (cx - 6, cy - r - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )

        return view

    def create_bottom_panel_multi(self, frame_width, other_tracker=None):
        """Bottom panel aggregating control and pure-CV cues for up to two cameras"""
        panel_height = 220
        panel = np.ones((panel_height, frame_width, 3), dtype=np.uint8) * 25

        section_w = frame_width // (2 if other_tracker else 1)
        trackers = (
            [(self, "Cam1"), (other_tracker, "Cam2")]
            if other_tracker
            else [(self, "Cam1")]
        )

        x_offset = 0
        for trk, title in trackers:
            if trk is None:
                continue
            cv2.putText(
                panel,
                f"{title} - CONTROL",
                (x_offset + 10, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )
            ctrl_graph = trk.draw_mini_graph(
                section_w - 20,
                90,
                trk.control_history["x"],
                (0, 100, 255),
                "Ctrl X",
                (-1.2, 1.2),
            )
            panel[25 : 25 + 90, x_offset + 10 : x_offset + 10 + (section_w - 20)] = (
                ctrl_graph
            )
            ctrl_graph_y = trk.draw_mini_graph(
                section_w - 20,
                90,
                trk.control_history["y"],
                (0, 255, 100),
                "Ctrl Y",
                (-1.2, 1.2),
            )
            panel[120 : 120 + 90, x_offset + 10 : x_offset + 10 + (section_w - 20)] = (
                ctrl_graph_y
            )

            # Right side within section: Pure CV graphs
            inner_w = section_w - 20
            col_w = (inner_w // 2) - 5
            cv2.putText(
                panel,
                "Pure CV",
                (x_offset + inner_w // 2 + 10, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )
            yaw_g = trk.draw_mini_graph(
                col_w,
                90,
                trk.cv_pose_history["yaw"],
                (0, 200, 255),
                "Yaw d (deg)",
                None,
            )
            panel[
                25 : 25 + 90,
                x_offset + inner_w // 2 + 10 : x_offset + inner_w // 2 + 10 + col_w,
            ] = yaw_g
            head_g = trk.draw_mini_graph(
                col_w,
                90,
                trk.cv_pose_history["heading"],
                (0, 255, 200),
                "Heading (deg)",
                None,
            )
            panel[
                120 : 120 + 90,
                x_offset + inner_w // 2 + 10 : x_offset + inner_w // 2 + 10 + col_w,
            ] = head_g

            x_offset += section_w

        # Divider between cams
        if other_tracker:
            cv2.line(
                panel,
                (frame_width // 2, 0),
                (frame_width // 2, panel_height),
                (60, 60, 60),
                2,
            )
        return panel

    def create_fusion_panel(self, width, height, other_tracker=None):
        """Fuse front and down camera nav into stable quaternion-based heading and display."""
        panel = np.ones((height, width, 3), dtype=np.uint8) * 28
        cv2.putText(panel, "FUSION (Front + Down)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # Extract candidates
        front_heading = self.heading_front_deg if self.role == "front" else (other_tracker.heading_front_deg if other_tracker else None)
        front_conf = self.heading_front_conf if self.role == "front" else (other_tracker.heading_front_conf if other_tracker else 0.0)

        if self.role == "down":
            down_hist = self.heading_history_down
            down_conf = self.confidence_history_down[-1] if len(self.confidence_history_down) else 0.0
        else:
            down_hist = other_tracker.heading_history_down if other_tracker else deque()
            down_conf = other_tracker.confidence_history_down[-1] if (other_tracker and len(other_tracker.confidence_history_down)) else 0.0

        down_heading = (float(np.mean(list(down_hist)[-5:])) if len(down_hist) > 0 else None)

        fused_text = "Fused: N/A"
        if front_heading is not None or down_heading is not None:
            # Create quaternions (yaw-only)
            if front_heading is None:
                q_front = None
                wf = 0.0
            else:
                q_front = self.yaw_pitch_roll_to_quaternion(front_heading, 0.0, 0.0)
                wf = max(0.05, min(1.0, front_conf))
            if down_heading is None:
                q_down = None
                wd = 0.0
            else:
                q_down = self.yaw_pitch_roll_to_quaternion(down_heading, 0.0, 0.0)
                wd = max(0.05, min(1.0, down_conf))
            if q_front and q_down:
                t = wd / (wf + wd + 1e-9)
                q_fused = self.slerp_quaternion(q_front, q_down, t)
                fused_yaw = self.quaternion_to_yaw_deg(q_fused)
                fused_text = f"Fused Heading: {fused_yaw:+.1f}°  (wf={wf:.2f}, wd={wd:.2f})"
            elif q_front:
                fused_yaw = front_heading
                fused_text = f"Fused Heading (front): {fused_yaw:+.1f}°"
            elif q_down:
                fused_yaw = down_heading
                fused_text = f"Fused Heading (down): {fused_yaw:+.1f}°"
        cv2.putText(panel, fused_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 200), 1)

        # Small graphs: front vs down headings
        graph_w = width // 2 - 20
        graph_h = height - 70
        # Front graph
        front_hist = deque(maxlen=50)
        if front_heading is not None:
            front_hist.extend([front_heading for _ in range(10)])
        g_front = self.draw_mini_graph(graph_w, graph_h, front_hist, (0, 200, 255), "Front Heading (deg)", None)
        panel[60 : 60 + graph_h, 10 : 10 + graph_w] = g_front
        # Down graph
        g_down = self.draw_mini_graph(graph_w, graph_h, down_hist, (0, 255, 150), "Down Heading (deg)", None)
        panel[60 : 60 + graph_h, 20 + graph_w : 20 + graph_w + graph_w] = g_down

        return panel

    def create_large_side_panel(self, total_height, title="CAM"):
        """Large side panel with organized PID and Pure CV graphs"""
        panel_width = 320
        panel = np.ones((total_height, panel_width, 3), dtype=np.uint8) * 20

        y = 10
        x_left = 10
        inner_w = panel_width - 20

        def place_block(block_img, desired_h):
            nonlocal y
            if y >= total_height:
                return
            available_h = max(0, total_height - y)
            if available_h == 0:
                return
            h_use = min(desired_h, available_h)
            # Ensure width correctness
            if block_img.shape[1] != inner_w or block_img.shape[0] != h_use:
                block_img = cv2.resize(block_img, (inner_w, h_use))
            panel[y : y + h_use, x_left : x_left + inner_w] = block_img
            y += h_use + 10

        cv2.putText(
            panel,
            f"{title} - PID & PURE CV",
            (10, y + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        y += 30

        # Row 1: Control X and Y (bigger)
        g_h = 110
        gx = self.draw_mini_graph(
            inner_w, g_h, self.control_history["x"], (0, 100, 255), "Control X", (-1.2, 1.2)
        )
        place_block(gx, g_h)
        gy = self.draw_mini_graph(
            inner_w, g_h, self.control_history["y"], (0, 255, 100), "Control Y", (-1.2, 1.2)
        )
        place_block(gy, g_h)

        # Row 2: Control Z and PID components
        gz = self.draw_mini_graph(
            inner_w, g_h, self.control_history["z"], (255, 100, 0), "Control Z", (-1.2, 1.2)
        )
        place_block(gz, g_h)
        pid_comp_h = 130
        pid_comp = self.draw_pid_components(inner_w, pid_comp_h)
        place_block(pid_comp, pid_comp_h)

        # Row 3: Pure CV Yaw delta and Heading
        cv_yaw = self.draw_mini_graph(
            inner_w, g_h, self.cv_pose_history["yaw"], (0, 200, 255), "Yaw d (deg)", None
        )
        place_block(cv_yaw, g_h)
        cv_head = self.draw_mini_graph(
            inner_w, g_h, self.cv_pose_history["heading"], (0, 255, 200), "Heading (deg)", None
        )
        place_block(cv_head, g_h)

        # Optional: Flow speed and Roll
        cv_flow = self.draw_mini_graph(
            inner_w, 90, self.flow_speed_history, (255, 200, 0), "Flow Speed (px)", None
        )
        place_block(cv_flow, 90)
        cv_roll = self.draw_mini_graph(
            inner_w, 90, self.cv_pose_history["roll"], (200, 255, 0), "Roll (deg)", None
        )
        place_block(cv_roll, 90)

        return panel

    def draw_stacked_errors(self, width, height):
        """Draw stacked error graphs"""
        panel = np.ones((height, width, 3), dtype=np.uint8) * 30

        cv2.putText(
            panel,
            "POSITION ERRORS (meters)",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
        )

        if len(self.error_history["x"]) < 2:
            return panel

        margin_left = 50
        margin_right = 20
        margin_top = 35
        margin_bottom = 20

        plot_width = width - margin_left - margin_right
        plot_height = height - margin_top - margin_bottom

        # Draw axes
        cv2.line(
            panel,
            (margin_left, margin_top),
            (margin_left, height - margin_bottom),
            (150, 150, 150),
            2,
        )
        cv2.line(
            panel,
            (margin_left, height - margin_bottom),
            (width - margin_right, height - margin_bottom),
            (150, 150, 150),
            2,
        )

        # Zero line
        zero_y = margin_top + plot_height // 2
        cv2.line(
            panel,
            (margin_left, zero_y),
            (width - margin_right, zero_y),
            (80, 80, 80),
            1,
        )

        # Determine y-range
        all_errors = (
            list(self.error_history["x"])
            + list(self.error_history["y"])
            + list(self.error_history["z"])
        )
        if all_errors:
            max_error = max(abs(min(all_errors)), abs(max(all_errors)), 0.1)
            y_range = (-max_error * 1.1, max_error * 1.1)
        else:
            y_range = (-1, 1)

        # Plot three error lines
        for axis_name, color in [
            ("x", (0, 100, 255)),
            ("y", (0, 255, 100)),
            ("z", (255, 100, 0)),
        ]:
            data = list(self.error_history[axis_name])
            if len(data) < 2:
                continue

            points = []
            for i, value in enumerate(data):
                x = margin_left + int((i / max(len(data) - 1, 1)) * plot_width)
                normalized = (value - y_range[0]) / (y_range[1] - y_range[0])
                normalized = max(0, min(1, normalized))
                y = margin_top + int((1 - normalized) * plot_height)
                points.append((x, y))

            for i in range(1, len(points)):
                cv2.line(panel, points[i - 1], points[i], color, 2, cv2.LINE_AA)

        # Y-axis labels
        cv2.putText(
            panel,
            f"+{y_range[1]:.2f}",
            (5, margin_top + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (200, 200, 200),
            1,
        )
        cv2.putText(
            panel,
            "0.00",
            (5, zero_y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (200, 200, 200),
            1,
        )
        cv2.putText(
            panel,
            f"{y_range[0]:.2f}",
            (5, height - margin_bottom - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (200, 200, 200),
            1,
        )

        # Legend
        legend_y = height - 15
        cv2.putText(
            panel,
            "X",
            (margin_left + 20, legend_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 100, 255),
            1,
        )
        cv2.putText(
            panel,
            "Y",
            (margin_left + 60, legend_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 255, 100),
            1,
        )
        cv2.putText(
            panel,
            "Z",
            (margin_left + 100, legend_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 100, 0),
            1,
        )

        return panel

    def draw_combined_control(self, width, height):
        """Draw combined control signals graph"""
        panel = np.ones((height, width, 3), dtype=np.uint8) * 30

        cv2.putText(
            panel,
            "CONTROL SIGNALS",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
        )

        if len(self.control_history["x"]) < 2:
            return panel

        margin_left = 50
        margin_right = 20
        margin_top = 35
        margin_bottom = 20

        plot_width = width - margin_left - margin_right
        plot_height = height - margin_top - margin_bottom

        # Draw axes
        cv2.line(
            panel,
            (margin_left, margin_top),
            (margin_left, height - margin_bottom),
            (150, 150, 150),
            2,
        )
        cv2.line(
            panel,
            (margin_left, height - margin_bottom),
            (width - margin_right, height - margin_bottom),
            (150, 150, 150),
            2,
        )

        # Zero line
        zero_y = margin_top + plot_height // 2
        cv2.line(
            panel,
            (margin_left, zero_y),
            (width - margin_right, zero_y),
            (80, 80, 80),
            1,
        )

        y_range = (-1.2, 1.2)

        # Plot control signals
        for axis_name, color in [
            ("x", (0, 100, 255)),
            ("y", (0, 255, 100)),
            ("z", (255, 100, 0)),
        ]:
            data = list(self.control_history[axis_name])
            if len(data) < 2:
                continue

            points = []
            for i, value in enumerate(data):
                x = margin_left + int((i / max(len(data) - 1, 1)) * plot_width)
                normalized = (value - y_range[0]) / (y_range[1] - y_range[0])
                normalized = max(0, min(1, normalized))
                y = margin_top + int((1 - normalized) * plot_height)
                points.append((x, y))

            for i in range(1, len(points)):
                cv2.line(panel, points[i - 1], points[i], color, 2, cv2.LINE_AA)

        # Y-axis labels
        cv2.putText(
            panel,
            "+1.2",
            (5, margin_top + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (200, 200, 200),
            1,
        )
        cv2.putText(
            panel,
            "0.0",
            (10, zero_y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (200, 200, 200),
            1,
        )
        cv2.putText(
            panel,
            "-1.2",
            (5, height - margin_bottom - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (200, 200, 200),
            1,
        )

        # Current values
        if len(self.control_history["x"]) > 0:
            curr_x = list(self.control_history["x"])[-1]
            curr_y = list(self.control_history["y"])[-1]
            curr_z = list(self.control_history["z"])[-1]

            val_y = height - 15
            cv2.putText(
                panel,
                f"X:{curr_x:+.3f}",
                (margin_left + 20, val_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 100, 255),
                1,
            )
            cv2.putText(
                panel,
                f"Y:{curr_y:+.3f}",
                (margin_left + 90, val_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 255, 100),
                1,
            )
            cv2.putText(
                panel,
                f"Z:{curr_z:+.3f}",
                (margin_left + 160, val_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 100, 0),
                1,
            )

        return panel

    def draw_stats_panel(self, width, height):
        """Draw statistics and telemetry panel"""
        panel = np.ones((height, width, 3), dtype=np.uint8) * 30

        cv2.putText(
            panel,
            "TELEMETRY",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
        )

        y_offset = 45
        line_height = 22

        # FPS
        if len(self.fps_history) > 0:
            avg_fps = np.mean(list(self.fps_history))
            cv2.putText(
                panel,
                f"FPS: {avg_fps:.1f}",
                (15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
            )
            y_offset += line_height

        # Distance
        if len(self.distance_history) > 0:
            curr_dist = list(self.distance_history)[-1]
            avg_dist = np.mean(list(self.distance_history))
            cv2.putText(
                panel,
                f"Distance: {curr_dist:.2f}m",
                (15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (100, 200, 255),
                1,
            )
            y_offset += line_height
            cv2.putText(
                panel,
                f"Avg Dist: {avg_dist:.2f}m",
                (15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (150, 150, 255),
                1,
            )
            y_offset += line_height

        # Velocity
        if len(self.velocity_history) > 0:
            avg_vel = np.mean(list(self.velocity_history))
            cv2.putText(
                panel,
                f"Velocity: {avg_vel:.2f}m/s",
                (15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 200, 0),
                1,
            )
            y_offset += line_height

        # Feature similarity
        if self.use_dinov2 and len(self.feature_similarities) > 0:
            sim = self.feature_similarities[-1]
            sim_color = (0, 255, 0) if sim >= self.feature_threshold else (0, 165, 255)
            cv2.putText(
                panel,
                f"Feature Sim: {sim:.3f}",
                (15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                sim_color,
                1,
            )
            y_offset += line_height

        # Tracking state
        y_offset += 10
        if self.lost_track_counter == 0:
            cv2.putText(
                panel,
                "Status: TRACKING",
                (15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                2,
            )
        else:
            cv2.putText(
                panel,
                f"Status: LOST ({self.lost_track_counter})",
                (15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                2,
            )
        y_offset += line_height + 5

        # PID Parameters
        cv2.line(panel, (10, y_offset), (width - 10, y_offset), (80, 80, 80), 1)
        y_offset += 15
        cv2.putText(
            panel,
            "PID Parameters:",
            (15, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1,
        )
        y_offset += 18

        cv2.putText(
            panel,
            f"Kp: {self.pid_x.kp:.3f}",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (180, 180, 180),
            1,
        )
        y_offset += 16
        cv2.putText(
            panel,
            f"Ki: {self.pid_x.ki:.3f}",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (180, 180, 180),
            1,
        )
        y_offset += 16
        cv2.putText(
            panel,
            f"Kd: {self.pid_x.kd:.3f}",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (180, 180, 180),
            1,
        )

        return panel

    def visualize_tracking(self, frame, box, control_x, control_y, control_z):
        """Main visualization with all overlays"""
        result = frame.copy()
        h, w = result.shape[:2]

        # FPS in top-right corner
        fps = self.update_fps()
        cv2.putText(
            result,
            f"FPS: {fps:.1f}",
            (w - 120, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        # Depth map overlay (top-left, small)
        if self.use_depth and self.current_depth_map is not None:
            depth_viz = self.depth_estimator.visualize_depth_map(self.current_depth_map)
            depth_small = cv2.resize(depth_viz, (w // 6, h // 6))
            y_end, x_end = depth_small.shape[0], depth_small.shape[1]
            result[5 : 5 + y_end, 5 : 5 + x_end] = cv2.addWeighted(
                result[5 : 5 + y_end, 5 : 5 + x_end], 0.5, depth_small, 0.5, 0
            )
            cv2.rectangle(result, (5, 5), (5 + x_end, 5 + y_end), (255, 255, 255), 2)
            cv2.putText(
                result,
                "DEPTH",
                (10, 5 + y_end + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
            )

        if box is None:
            if self.lost_track_counter > 0:
                cv2.putText(
                    result,
                    f"LOST TRACK ({self.lost_track_counter})",
                    (w // 2 - 100, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
            return result

        # Get box info
        xyxy = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = map(int, xyxy)
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        # Draw bounding box
        box_color = (0, 255, 0)
        if self.use_dinov2 and len(self.feature_similarities) > 0:
            if self.feature_similarities[-1] < self.feature_threshold:
                box_color = (0, 165, 255)

        cv2.rectangle(result, (x1, y1), (x2, y2), box_color, 3)

        # Draw center crosshair
        cv2.drawMarker(
            result, (center_x, center_y), (0, 255, 255), cv2.MARKER_CROSS, 25, 3
        )

        # Line from image center to object
        cv2.line(
            result,
            (self.image_center_x, self.image_center_y),
            (center_x, center_y),
            (255, 0, 255),
            2,
            cv2.LINE_AA,
        )

        # Image center indicator
        cv2.circle(
            result, (self.image_center_x, self.image_center_y), 8, (0, 0, 255), -1
        )
        cv2.circle(
            result, (self.image_center_x, self.image_center_y), 12, (255, 255, 255), 2
        )

        # Trajectory
        if len(self.tracked_positions) > 1:
            points = np.array(self.tracked_positions, dtype=np.int32)
            for i in range(1, len(points)):
                alpha = i / len(points)
                color = (int(255 * (1 - alpha)), int(150 * alpha), int(255 * alpha))
                cv2.line(
                    result,
                    tuple(points[i - 1]),
                    tuple(points[i]),
                    color,
                    2,
                    cv2.LINE_AA,
                )

        # Calculate metrics
        distance_m = self.estimate_distance_meters(box)
        if distance_m:
            self.distance_history.append(distance_m)

        vx, vy, speed = self.estimate_velocity((center_x, center_y))
        self.velocity_history.append(speed)

        # Info overlay (top-right panel with semi-transparent background)
        panel_x = w - 280
        panel_y = 60
        panel_w = 270
        panel_h = 210

        overlay = result.copy()
        cv2.rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + panel_w, panel_y + panel_h),
            (0, 0, 0),
            -1,
        )
        result = cv2.addWeighted(result, 0.7, overlay, 0.3, 0)

        y = panel_y + 25
        line_h = 22

        # Class and ID
        cls_name = self.model.names[int(box.cls.item())]
        conf = float(box.conf.item())
        label = f"{cls_name} {conf:.2f}"
        if box.id is not None:
            label = f"ID:{int(box.id.item())} " + label
        cv2.putText(
            result,
            label,
            (panel_x + 10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
        )
        y += line_h
        # Det count and YOLO runtime info
        cv2.putText(
            result,
            f"Detections: {len(self.model.results[-1].boxes) if hasattr(self.model,'results') and self.model.results else 'n/a'}",
            (panel_x + 10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (150, 200, 255),
            1,
        )
        y += line_h
        cv2.putText(
            result,
            f"YOLO[{self.role}]: {self.yolo_device} fp16={self.yolo_fp16} sz={self.yolo_imgsz}",
            (panel_x + 10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1,
        )
        y += line_h

        # Distance
        if distance_m:
            cv2.putText(
                result,
                f"Dist: {distance_m:.2f}m",
                (panel_x + 10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (100, 200, 255),
                1,
            )
            y += line_h

        # Velocity
        cv2.putText(
            result,
            f"Speed: {speed:.2f}m/s",
            (panel_x + 10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 200, 0),
            1,
        )
        y += line_h

        # Offset from center
        offset_x = self.pixel_to_meter_ratio * (center_x - self.image_center_x)
        offset_y = self.pixel_to_meter_ratio * (center_y - self.image_center_y)
        cv2.putText(
            result,
            f"Offset: ({offset_x:+.2f}, {offset_y:+.2f})m",
            (panel_x + 10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1,
        )
        y += line_h + 5

        # Control signals
        cv2.putText(
            result,
            "Control:",
            (panel_x + 10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )
        y += line_h - 5
        if control_x is not None:
            cv2.putText(
                result,
                f"X: {control_x:+.3f}",
                (panel_x + 20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 100, 255),
                1,
            )
            y += line_h - 8
            cv2.putText(
                result,
                f"Y: {control_y:+.3f}",
                (panel_x + 20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 255, 100),
                1,
            )
            y += line_h - 8
            cv2.putText(
                result,
                f"Z: {control_z:+.3f}",
                (panel_x + 20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 100, 0),
                1,
            )

        return result

    def reset_tracking(self):
        self.current_track_id = None
        self.target_features = None
        self.target_position = None
        self.target_depth_history.clear()
        self.tracked_positions.clear()
        self.lost_track_counter = 0
        self.pid_x.reset()
        self.pid_y.reset()
        self.pid_z.reset()
        if self.depth_estimator:
            self.depth_estimator.clear_cache()
        print("✓ Tracking reset")


def main():
    parser = argparse.ArgumentParser(
        description="Advanced Tracker with Comprehensive Visualization"
    )
    parser.add_argument(
        "--source", type=str, default="0", help="Video source (0=webcam)"
    )
    parser.add_argument(
        "--source2", type=str, default=None, help="Second video source (optional)"
    )
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="YOLO model")
    parser.add_argument("--model-front", type=str, default=None, help="YOLO model path for front camera")
    parser.add_argument("--model-down", type=str, default=None, help="YOLO model path for down camera")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size")
    parser.add_argument(
        "--depth-model", type=str, default="midas", choices=["midas", "zoedepth"]
    )
    parser.add_argument("--no-dinov2", action="store_true", help="Disable DINOv2")
    parser.add_argument(
        "--no-depth", action="store_true", help="Disable depth estimation"
    )
    parser.add_argument(
        "--target-class", type=int, default=None, help="Target class ID"
    )
    parser.add_argument("--output", type=str, default=None, help="Output video path")
    args = parser.parse_args()

    print("Initializing Advanced Object Tracker...")
    tracker = AdvancedObjectTracker(
        model_path=(args.model_front if args.model_front else args.model),
        conf_threshold=args.conf,
        use_dinov2=not args.no_dinov2,
        use_depth=not args.no_depth,
        depth_model=args.depth_model,
        target_class=args.target_class,
        role="front",
    )

    source = args.source if not args.source.isdigit() else int(args.source)
    cap = cv2.VideoCapture(source)

    # Optional second source
    cap2 = None
    tracker2 = None
    if args.source2:
        src2 = args.source2 if not args.source2.isdigit() else int(args.source2)
        cap2 = cv2.VideoCapture(src2)
        if not cap2.isOpened():
            print(
                f"Warning: Could not open second source {args.source2}. Running single stream."
            )
            cap2 = None
        else:
            tracker2 = AdvancedObjectTracker(
                model_path=(args.model_down if args.model_down else (args.model_front if args.model_front else args.model)),
                conf_threshold=args.conf,
                use_dinov2=not args.no_dinov2,
                use_depth=not args.no_depth,
                depth_model=args.depth_model,
                target_class=args.target_class,
                role="down",
            )

    if not cap.isOpened():
        print(f"Error: Could not open {source}")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if cap2:
        fps2 = int(cap2.get(cv2.CAP_PROP_FPS)) or fps
        width2 = int(cap2.get(cv2.CAP_PROP_FRAME_WIDTH))
        height2 = int(cap2.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Source1: {source} | {width}x{height} @ {fps}FPS")
        print(f"Source2: {args.source2} | {width2}x{height2} @ {fps2}FPS")
    else:
        print(f"Source: {source} | Resolution: {width}x{height} @ {fps}FPS")
    print("\nControls:")
    print("  'q' - Quit")
    print("  'r' - Reset tracking")
    print("  '+'/'-' - Adjust PID gains")
    print("\nStarting...\n")

    writer = None
    if args.output:
        # Output dimensions adapt to grid, side panels, and bottom panel
        sidebar_w = 320 * 2  # left + right
        if cap2:
            # Grid is 2x2
            output_width = width * 2 + sidebar_w
            output_height = height * 2 + 220
        else:
            # Grid is 1x2
            output_width = width * 2 + sidebar_w
            output_height = height + 220
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            args.output, fourcc, fps, (output_width, output_height)
        )
        print(f"Recording to: {args.output}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            tracker.frame_count += 1

            if tracker.image_center_x is None:
                tracker.setup_image_size(frame)

            # Update depth
            tracker.update_depth_map(frame)

            # Detect and track
            results = tracker.detect_objects(frame)
            target_box = tracker.select_target(frame, results)

            # Compute control
            control_x, control_y, control_z = tracker.compute_control_signals(
                target_box
            )

            # DL View (detections + PID overlays)
            dl_view_1 = tracker.visualize_tracking(
                frame, target_box, control_x, control_y, control_z
            )
            # Pure CV View
            cv_view_1 = tracker.render_pure_cv_view(frame, camera_hint="front")
            # Top row for single cam case
            top_row = np.hstack(
                [
                    dl_view_1,
                    cv2.resize(cv_view_1, (dl_view_1.shape[1], dl_view_1.shape[0])),
                ]
            )

            # Process second stream if available
            if cap2 and tracker2:
                ret2, frame2 = cap2.read()
                if not ret2:
                    # If second stream ends, continue showing first
                    cap2.release()
                    cap2 = None
                else:
                    tracker2.frame_count += 1
                    if tracker2.image_center_x is None:
                        tracker2.setup_image_size(frame2)
                    tracker2.update_depth_map(frame2)
                    results2 = tracker2.detect_objects(frame2)
                    target_box2 = tracker2.select_target(frame2, results2)
                    cx2, cy2, cz2 = tracker2.compute_control_signals(target_box2)
                    dl_view_2 = tracker2.visualize_tracking(
                        frame2, target_box2, cx2, cy2, cz2
                    )
                    cv_view_2 = tracker2.render_pure_cv_view(frame2, camera_hint="down")
                    # Build 2x2 grid
                    row1 = np.hstack(
                        [
                            dl_view_1,
                            cv2.resize(
                                cv_view_1, (dl_view_1.shape[1], dl_view_1.shape[0])
                            ),
                        ]
                    )
                    row2 = np.hstack(
                        [
                            dl_view_2,
                            cv2.resize(
                                cv_view_2, (dl_view_2.shape[1], dl_view_2.shape[0])
                            ),
                        ]
                    )
                    # Align row widths
                    if row1.shape[1] != row2.shape[1]:
                        target_w = min(row1.shape[1], row2.shape[1])
                        row1 = cv2.resize(row1, (target_w, row1.shape[0]))
                        row2 = cv2.resize(row2, (target_w, row2.shape[0]))
                    grid = np.vstack([row1, row2])
                    # Add large side panels on both sides (use tracker1 on left, tracker2 on right)
                    left_panel = tracker.create_large_side_panel(
                        grid.shape[0], title="Cam1"
                    )
                    right_panel = tracker2.create_large_side_panel(
                        grid.shape[0], title="Cam2"
                    )
                    grid_with_sides = np.hstack([left_panel, grid, right_panel])
                    # Bottom multi panel + Fusion panel stacked
                    bottom_panel = tracker.create_bottom_panel_multi(grid_with_sides.shape[1], tracker2)
                    fusion_panel = tracker.create_fusion_panel(grid_with_sides.shape[1], 140, other_tracker=tracker2)
                    final_output = np.vstack([grid_with_sides, fusion_panel, bottom_panel])
            else:
                # Single stream: 1x2 (DL, PureCV)
                grid = top_row
                left_panel = tracker.create_large_side_panel(
                    grid.shape[0], title="Cam1"
                )
                # Mirror left panel info on right for visual balance
                right_panel = tracker.create_large_side_panel(
                    grid.shape[0], title="Cam1"
                )
                grid_with_sides = np.hstack([left_panel, grid, right_panel])
                bottom_panel = tracker.create_bottom_panel_multi(grid_with_sides.shape[1], None)
                fusion_panel = tracker.create_fusion_panel(grid_with_sides.shape[1], 140, other_tracker=None)
                final_output = np.vstack([grid_with_sides, fusion_panel, bottom_panel])

            # Display
            window_title = (
                "Visual Nav - DL & PureCV (Dual)"
                if cap2 and tracker2
                else "Visual Nav - DL & PureCV"
            )
            cv2.imshow(window_title, final_output)

            if writer is not None:
                writer.write(final_output)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                tracker.reset_tracking()
                if tracker2:
                    tracker2.reset_tracking()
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
                if tracker2:
                    tracker2.pid_x.tune(
                        kp=tracker2.pid_x.kp * 1.1,
                        ki=tracker2.pid_x.ki * 1.1,
                        kd=tracker2.pid_x.kd * 1.1,
                    )
                    tracker2.pid_y.tune(
                        kp=tracker2.pid_y.kp * 1.1,
                        ki=tracker2.pid_y.ki * 1.1,
                        kd=tracker2.pid_y.kd * 1.1,
                    )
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
                if tracker2:
                    tracker2.pid_x.tune(
                        kp=tracker2.pid_x.kp * 0.9,
                        ki=tracker2.pid_x.ki * 0.9,
                        kd=tracker2.pid_x.kd * 0.9,
                    )
                    tracker2.pid_y.tune(
                        kp=tracker2.pid_y.kp * 0.9,
                        ki=tracker2.pid_y.ki * 0.9,
                        kd=tracker2.pid_y.kd * 0.9,
                    )

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        cap.release()
        if cap2:
            cap2.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        print("\n=== Statistics ===")
        print(f"Frames: {tracker.frame_count}")
        if tracker.fps_history:
            print(f"Avg FPS: {np.mean(list(tracker.fps_history)):.2f}")
        if tracker.feature_similarities:
            print(f"Avg Similarity: {np.mean(list(tracker.feature_similarities)):.3f}")
        if tracker.distance_history:
            print(f"Avg Distance: {np.mean(list(tracker.distance_history)):.2f}m")
        if tracker2:
            print("=== Stream 2 ===")
            print(f"Frames: {tracker2.frame_count}")
            if tracker2.fps_history:
                print(f"Avg FPS: {np.mean(list(tracker2.fps_history)):.2f}")
            if tracker2.feature_similarities:
                print(
                    f"Avg Similarity: {np.mean(list(tracker2.feature_similarities)):.3f}"
                )
            if tracker2.distance_history:
                print(f"Avg Distance: {np.mean(list(tracker2.distance_history)):.2f}m")
        print("==================")


if __name__ == "__main__":
    main()
