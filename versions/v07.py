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
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg


class DepthEstimator:
    """
    Monocular depth estimation using ZoeDepth or MiDaS
    """

    def __init__(
        self, model_type="midas", device="cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = device
        self.model_type = model_type

        print(f"Loading {model_type.upper()} depth model on {device}...")

        if model_type == "zoedepth":
            try:
                # ZoeDepth - try different variants
                print("Attempting to load ZoeDepth...")
                # Try ZoeD_N (smaller, more compatible)
                try:
                    self.model = torch.hub.load(
                        "isl-org/ZoeDepth", "ZoeD_N", pretrained=True
                    )
                    print("✓ ZoeDepth (ZoeD_N) loaded successfully")
                except:
                    # Try ZoeD_NK
                    self.model = torch.hub.load(
                        "isl-org/ZoeDepth", "ZoeD_NK", pretrained=True, trust_repo=True
                    )
                    print("✓ ZoeDepth (ZoeD_NK) loaded successfully")
            except Exception as e:
                print(f"⚠ Failed to load ZoeDepth: {str(e)[:200]}")
                print("Falling back to MiDaS...")
                model_type = "midas"
                self.model_type = "midas"

        if model_type == "midas":
            # MiDaS - try different models in order of preference
            try:
                # Try DPT_Large first (best quality but requires timm)
                self.model = torch.hub.load("intel-isl/MiDaS", "DPT_Large")
                self.transform = torch.hub.load(
                    "intel-isl/MiDaS", "transforms"
                ).dpt_transform
                print("✓ MiDaS DPT_Large loaded successfully")
            except Exception as e:
                print(f"⚠ Failed to load DPT_Large: {e}")
                try:
                    # Fallback to MiDaS_small (doesn't require timm)
                    print("Trying MiDaS_small (no timm required)...")
                    self.model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
                    self.transform = torch.hub.load(
                        "intel-isl/MiDaS", "transforms"
                    ).small_transform
                    print("✓ MiDaS_small loaded successfully")
                except Exception as e2:
                    print(f"⚠ Failed to load MiDaS_small: {e2}")
                    # Last resort: DPT_Hybrid
                    print("Trying DPT_Hybrid...")
                    self.model = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid")
                    self.transform = torch.hub.load(
                        "intel-isl/MiDaS", "transforms"
                    ).dpt_transform
                    print("✓ MiDaS DPT_Hybrid loaded successfully")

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
        Extract depth for specific bounding box with improved accuracy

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

        # Use multiple strategies for better accuracy
        # Strategy 1: Center region (most reliable for object depth)
        center_h, center_w = depth_roi.shape[0] // 2, depth_roi.shape[1] // 2
        margin_h, margin_w = max(1, center_h // 3), max(1, center_w // 3)

        center_roi = depth_roi[
            center_h - margin_h : center_h + margin_h,
            center_w - margin_w : center_w + margin_w,
        ]

        # Strategy 2: Remove outliers using percentiles
        # This helps with noisy depth estimates
        depth_values = center_roi.flatten()
        p25, p75 = np.percentile(depth_values, [25, 75])
        iqr = p75 - p25

        # Filter outliers (values outside 1.5*IQR)
        lower_bound = p25 - 1.5 * iqr
        upper_bound = p75 + 1.5 * iqr
        filtered_depths = depth_values[
            (depth_values >= lower_bound) & (depth_values <= upper_bound)
        ]

        if len(filtered_depths) > 0:
            mean_depth = float(np.mean(filtered_depths))
            median_depth = float(np.median(filtered_depths))
            min_depth = float(np.min(filtered_depths))
        else:
            # Fallback to full center ROI
            mean_depth = float(np.mean(center_roi))
            median_depth = float(np.median(center_roi))
            min_depth = float(np.min(center_roi))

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

        # Store component contributions for visualization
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

        # Store individual components
        self.p_term = self.kp * error
        self.i_term = self.ki * self.integral
        self.d_term = self.kd * derivative

        output = self.p_term + self.i_term + self.d_term
        output = np.clip(output, self.output_limits[0], self.output_limits[1])

        self.previous_error = error
        self.last_time = current_time

        return output

    def get_components(self):
        """Get PID component values for visualization"""
        return {
            "P": self.p_term,
            "I": self.i_term,
            "D": self.d_term,
            "error": self.previous_error,
        }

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

        # Control signal history for plotting
        self.control_history = {
            "x": deque(maxlen=150),
            "y": deque(maxlen=150),
            "z": deque(maxlen=150),
            "timestamps": deque(maxlen=150),
        }

        # Error history for all axes
        self.error_history = {
            "x": deque(maxlen=150),
            "y": deque(maxlen=150),
            "z": deque(maxlen=150),
        }

        # Velocity estimation
        self.velocity_history = deque(maxlen=30)
        self.last_position = None
        self.last_position_time = time.time()

        # Distance/depth in meters
        self.distance_history = deque(maxlen=100)

        # Calibration: pixels to meters (adjust based on camera setup)
        # Assuming standard camera at ~2m distance, typical person width ~0.5m
        self.pixel_to_meter_ratio = 0.005  # Approximate, needs calibration

        # Setup plotting
        self.setup_plotting()

    def setup_image_size(self, frame):
        h, w = frame.shape[:2]
        self.image_center_x = w // 2
        self.image_center_y = h // 2

    def setup_plotting(self):
        """Setup matplotlib figure for real-time plotting - graph style"""
        self.graph_width = 1200
        self.graph_height = 250

    def pixels_to_meters(self, pixels):
        """Convert pixel measurements to meters"""
        return pixels * self.pixel_to_meter_ratio

    def estimate_velocity(self, current_position):
        """Estimate velocity in meters per second"""
        if self.last_position is None:
            self.last_position = current_position
            self.last_position_time = time.time()
            return 0.0, 0.0

        current_time = time.time()
        dt = current_time - self.last_position_time

        if dt <= 0:
            return 0.0, 0.0

        # Calculate displacement in pixels
        dx = current_position[0] - self.last_position[0]
        dy = current_position[1] - self.last_position[1]

        # Convert to meters and calculate velocity
        vx = self.pixels_to_meters(dx) / dt
        vy = self.pixels_to_meters(dy) / dt

        # Store for next iteration
        self.last_position = current_position
        self.last_position_time = current_time

        return vx, vy

    def estimate_distance_meters(self, box):
        """Estimate distance to object in meters using depth or bbox size"""
        if self.use_depth and len(self.target_depth_history) > 0:
            # Use depth estimation
            depth = np.median(list(self.target_depth_history))

            if self.depth_estimator.model_type == "zoedepth":
                # ZoeDepth gives metric depth directly
                return depth
            else:
                # MiDaS gives relative depth, convert to approximate meters
                # Normalize and scale (this is approximate)
                # Lower MiDaS values = closer, higher = farther
                # Typical range: 0-100, map to reasonable distance range
                return max(0.5, min(10.0, 100.0 / (depth + 1)))
        else:
            # Fallback: estimate from bounding box size
            xyxy = box.xyxy.cpu().numpy()[0]
            width = xyxy[2] - xyxy[0]
            height = xyxy[3] - xyxy[1]

            # Assume typical object height (e.g., person ~1.7m)
            # Distance = (real_height * focal_length) / pixel_height
            # Simplified approximation
            assumed_real_height = 1.7  # meters
            focal_length_approx = 500  # pixels (typical for webcam)

            if height > 0:
                distance = (assumed_real_height * focal_length_approx) / height
                return max(0.5, min(15.0, distance))

            return None

    def update_control_history(self, control_x, control_y, control_z):
        """Update control signal history"""
        if control_x is not None:
            self.control_history["x"].append(control_x)
            self.control_history["y"].append(control_y)
            self.control_history["z"].append(control_z)
            self.control_history["timestamps"].append(len(self.control_history["x"]))

            # Store errors
            self.error_history["x"].append(
                self.pid_x.previous_error * self.pixel_to_meter_ratio
            )
            self.error_history["y"].append(
                self.pid_y.previous_error * self.pixel_to_meter_ratio
            )
            self.error_history["z"].append(
                self.pid_z.previous_error * self.pixel_to_meter_ratio
            )

    def draw_graph_background(self, width, height, title, y_label, y_range=(-1.2, 1.2)):
        """Draw graph background with grid"""
        graph = np.ones((height, width, 3), dtype=np.uint8) * 40

        # Draw title
        cv2.putText(
            graph, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )

        # Draw axes
        margin_left = 60
        margin_right = 20
        margin_top = 40
        margin_bottom = 30

        # Y-axis
        cv2.line(
            graph,
            (margin_left, margin_top),
            (margin_left, height - margin_bottom),
            (200, 200, 200),
            2,
        )

        # X-axis
        cv2.line(
            graph,
            (margin_left, height - margin_bottom),
            (width - margin_right, height - margin_bottom),
            (200, 200, 200),
            2,
        )

        # Draw zero line
        zero_y = int(margin_top + (height - margin_top - margin_bottom) / 2)
        cv2.line(
            graph,
            (margin_left, zero_y),
            (width - margin_right, zero_y),
            (100, 100, 100),
            1,
            cv2.LINE_AA,
        )

        # Draw horizontal grid lines
        for i in range(5):
            y = margin_top + i * (height - margin_top - margin_bottom) // 4
            cv2.line(
                graph,
                (margin_left, y),
                (width - margin_right, y),
                (60, 60, 60),
                1,
                cv2.LINE_AA,
            )

            # Y-axis labels
            value = y_range[1] - (y_range[1] - y_range[0]) * i / 4
            cv2.putText(
                graph,
                f"{value:.1f}",
                (5, y + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (200, 200, 200),
                1,
            )

        # Draw vertical grid lines
        for i in range(6):
            x = margin_left + i * (width - margin_left - margin_right) // 5
            cv2.line(
                graph,
                (x, margin_top),
                (x, height - margin_bottom),
                (60, 60, 60),
                1,
                cv2.LINE_AA,
            )

        return graph, margin_left, margin_right, margin_top, margin_bottom

    def plot_line_on_graph(
        self, graph, data, color, margins, y_range=(-1.2, 1.2), thickness=2
    ):
        """Plot a line on the graph"""
        if len(data) < 2:
            return graph

        margin_left, margin_right, margin_top, margin_bottom = margins
        height, width = graph.shape[:2]

        plot_width = width - margin_left - margin_right
        plot_height = height - margin_top - margin_bottom

        points = []
        data_list = list(data)

        for i, value in enumerate(data_list):
            # X position
            x = margin_left + int((i / max(len(data_list) - 1, 1)) * plot_width)

            # Y position (inverted, normalized to y_range)
            normalized = (value - y_range[0]) / (y_range[1] - y_range[0])
            normalized = max(0, min(1, normalized))  # Clamp
            y = margin_top + int((1 - normalized) * plot_height)

            points.append((x, y))

        # Draw lines connecting points
        for i in range(1, len(points)):
            cv2.line(graph, points[i - 1], points[i], color, thickness, cv2.LINE_AA)

        return graph

    def generate_plot_image(self):
        """Generate comprehensive graphs as numpy array"""
        total_width = self.graph_width
        graph_h = self.graph_height

        # Create 3 separate graphs vertically stacked
        graphs = []

        # Graph 1: Control Signals (X, Y, Z)
        graph1, *margins = self.draw_graph_background(
            total_width,
            graph_h,
            "Control Signals Over Time",
            "Control Value",
            (-1.2, 1.2),
        )

        if len(self.control_history["x"]) > 0:
            graph1 = self.plot_line_on_graph(
                graph1,
                self.control_history["x"],
                (0, 100, 255),
                margins,
                (-1.2, 1.2),
                2,
            )  # Red (BGR)
            graph1 = self.plot_line_on_graph(
                graph1,
                self.control_history["y"],
                (0, 255, 100),
                margins,
                (-1.2, 1.2),
                2,
            )  # Green
            graph1 = self.plot_line_on_graph(
                graph1,
                self.control_history["z"],
                (255, 100, 0),
                margins,
                (-1.2, 1.2),
                2,
            )  # Blue

            # Legend
            cv2.putText(
                graph1,
                "X-axis",
                (total_width - 200, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 100, 255),
                2,
            )
            cv2.putText(
                graph1,
                "Y-axis",
                (total_width - 200, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 100),
                2,
            )
            cv2.putText(
                graph1,
                "Z-axis",
                (total_width - 200, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 100, 0),
                2,
            )

            # Current values
            if len(self.control_history["x"]) > 0:
                curr_x = list(self.control_history["x"])[-1]
                curr_y = list(self.control_history["y"])[-1]
                curr_z = list(self.control_history["z"])[-1]
                cv2.putText(
                    graph1,
                    f"X:{curr_x:+.3f}",
                    (total_width - 120, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 100, 255),
                    1,
                )
                cv2.putText(
                    graph1,
                    f"Y:{curr_y:+.3f}",
                    (total_width - 120, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 100),
                    1,
                )
                cv2.putText(
                    graph1,
                    f"Z:{curr_z:+.3f}",
                    (total_width - 120, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 100, 0),
                    1,
                )

        graphs.append(graph1)

        # Graph 2: Error in meters
        max_error = 1.0
        if len(self.error_history["x"]) > 0:
            all_errors = (
                list(self.error_history["x"])
                + list(self.error_history["y"])
                + list(self.error_history["z"])
            )
            max_error = max(abs(min(all_errors)), abs(max(all_errors)), 0.5)

        graph2, *margins = self.draw_graph_background(
            total_width,
            graph_h,
            "Position Error (meters)",
            "Error (m)",
            (-max_error, max_error),
        )

        if len(self.error_history["x"]) > 0:
            graph2 = self.plot_line_on_graph(
                graph2,
                self.error_history["x"],
                (0, 100, 255),
                margins,
                (-max_error, max_error),
                2,
            )
            graph2 = self.plot_line_on_graph(
                graph2,
                self.error_history["y"],
                (0, 255, 100),
                margins,
                (-max_error, max_error),
                2,
            )
            graph2 = self.plot_line_on_graph(
                graph2,
                self.error_history["z"],
                (255, 100, 0),
                margins,
                (-max_error, max_error),
                2,
            )

            # Current errors
            if len(self.error_history["x"]) > 0:
                err_x = list(self.error_history["x"])[-1]
                err_y = list(self.error_history["y"])[-1]
                err_z = list(self.error_history["z"])[-1]
                cv2.putText(
                    graph2,
                    f"X:{err_x:+.3f}m",
                    (total_width - 150, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 100, 255),
                    1,
                )
                cv2.putText(
                    graph2,
                    f"Y:{err_y:+.3f}m",
                    (total_width - 150, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 100),
                    1,
                )
                cv2.putText(
                    graph2,
                    f"Z:{err_z:+.3f}m",
                    (total_width - 150, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 100, 0),
                    1,
                )

        graphs.append(graph2)

        # Graph 3: Distance over time
        graph3, *margins = self.draw_graph_background(
            total_width, graph_h, "Distance to Target (meters)", "Distance (m)", (0, 10)
        )

        if len(self.distance_history) > 0:
            graph3 = self.plot_line_on_graph(
                graph3, self.distance_history, (100, 200, 255), margins, (0, 10), 3
            )

            # Current distance
            curr_dist = list(self.distance_history)[-1]
            cv2.putText(
                graph3,
                f"Current: {curr_dist:.2f}m",
                (total_width - 200, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (100, 200, 255),
                2,
            )

            # Average distance
            avg_dist = np.mean(list(self.distance_history))
            cv2.putText(
                graph3,
                f"Average: {avg_dist:.2f}m",
                (total_width - 200, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (150, 150, 255),
                2,
            )

        graphs.append(graph3)

        # Stack all graphs vertically
        combined_graph = np.vstack(graphs)

        return combined_graph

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

        # Update control history
        self.update_control_history(control_x, control_y, control_z)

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
        """Visualize tracking with depth overlay and comprehensive metrics"""
        result = frame.copy()
        h, w = result.shape[:2]

        # FPS display
        fps = self.update_fps()
        avg_fps = np.mean(list(self.fps_history))
        cv2.putText(
            result,
            f"FPS: {fps:.1f}",
            (w - 120, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        # Depth visualization (smaller, in corner)
        if show_depth and self.use_depth and self.current_depth_map is not None:
            depth_viz = self.depth_estimator.visualize_depth_map(self.current_depth_map)
            depth_small = cv2.resize(depth_viz, (w // 5, h // 5))

            y_end = depth_small.shape[0]
            x_end = depth_small.shape[1]
            result[0:y_end, 0:x_end] = cv2.addWeighted(
                result[0:y_end, 0:x_end], 0.5, depth_small, 0.5, 0
            )

            cv2.rectangle(result, (0, 0), (x_end, y_end), (255, 255, 255), 2)
            cv2.putText(
                result,
                "DEPTH",
                (5, y_end + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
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

        # Get box info
        xyxy = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = map(int, xyxy)

        # Calculate metrics
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        width_px = x2 - x1
        height_px = y2 - y1

        # Convert to meters
        width_m = self.pixels_to_meters(width_px)
        height_m = self.pixels_to_meters(height_px)
        offset_x_m = self.pixels_to_meters(center_x - self.image_center_x)
        offset_y_m = self.pixels_to_meters(center_y - self.image_center_y)

        # Estimate distance
        distance_m = self.estimate_distance_meters(box)
        if distance_m:
            self.distance_history.append(distance_m)

        # Estimate velocity
        vx, vy = self.estimate_velocity((center_x, center_y))
        speed = math.sqrt(vx**2 + vy**2)
        self.velocity_history.append(speed)

        # Draw bounding box with gradient effect
        box_color = (0, 255, 0)
        if self.use_dinov2 and len(self.feature_similarities) > 0:
            recent_sim = self.feature_similarities[-1]
            if recent_sim < self.feature_threshold:
                box_color = (0, 165, 255)

        cv2.rectangle(result, (x1, y1), (x2, y2), box_color, 3)

        # Draw center crosshair
        cv2.drawMarker(
            result, (center_x, center_y), (0, 255, 255), cv2.MARKER_CROSS, 30, 3
        )

        # Draw line from image center to object center
        cv2.line(
            result,
            (self.image_center_x, self.image_center_y),
            (center_x, center_y),
            (255, 0, 255),
            2,
            cv2.LINE_AA,
        )

        # Draw trajectory with fading effect
        if len(self.tracked_positions) > 1:
            points = np.array(self.tracked_positions, dtype=np.int32)
            for i in range(1, len(points)):
                alpha = i / len(points)
                color = (int(255 * alpha), 0, int(255 * (1 - alpha)))
                cv2.line(
                    result,
                    tuple(points[i - 1]),
                    tuple(points[i]),
                    color,
                    2,
                    cv2.LINE_AA,
                )

        # Draw image center
        cv2.circle(
            result, (self.image_center_x, self.image_center_y), 8, (0, 0, 255), -1
        )
        cv2.circle(
            result, (self.image_center_x, self.image_center_y), 12, (0, 0, 255), 2
        )

        # Info panel (top-right)
        panel_x = w - 300
        panel_y = 60
        line_height = 25

        # Semi-transparent background for info panel
        overlay = result.copy()
        cv2.rectangle(
            overlay,
            (panel_x - 10, panel_y - 30),
            (w - 10, panel_y + 250),
            (0, 0, 0),
            -1,
        )
        result = cv2.addWeighted(result, 0.7, overlay, 0.3, 0)

        # Display class and ID
        cls_name = self.model.names[int(box.cls.item())]
        conf = float(box.conf.item())
        label = f"{cls_name} ({conf:.2f})"
        if box.id is not None:
            track_id = int(box.id.item())
            label = f"ID:{track_id} " + label

        cv2.putText(
            result,
            label,
            (panel_x, panel_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        panel_y += line_height

        # Distance
        if distance_m:
            cv2.putText(
                result,
                f"Distance: {distance_m:.2f}m",
                (panel_x, panel_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (100, 200, 255),
                2,
            )
            panel_y += line_height

        # Offset from center
        cv2.putText(
            result,
            f"Offset X: {offset_x_m:+.3f}m",
            (panel_x, panel_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 100, 255),
            1,
        )
        panel_y += line_height

        cv2.putText(
            result,
            f"Offset Y: {offset_y_m:+.3f}m",
            (panel_x, panel_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 100),
            1,
        )
        panel_y += line_height

        # Object size
        cv2.putText(
            result,
            f"Size: {width_m:.2f}x{height_m:.2f}m",
            (panel_x, panel_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )
        panel_y += line_height

        # Velocity
        cv2.putText(
            result,
            f"Speed: {speed:.2f}m/s",
            (panel_x, panel_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 200, 0),
            2,
        )
        panel_y += line_height

        cv2.putText(
            result,
            f"Vx: {vx:+.2f} m/s",
            (panel_x, panel_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 150, 0),
            1,
        )
        panel_y += line_height

        cv2.putText(
            result,
            f"Vy: {vy:+.2f} m/s",
            (panel_x, panel_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 150, 0),
            1,
        )
        panel_y += line_height

        # Control signals
        panel_y += 5
        cv2.putText(
            result,
            "Control Signals:",
            (panel_x, panel_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        panel_y += line_height

        if control_x is not None:
            cv2.putText(
                result,
                f"X: {control_x:+.3f}",
                (panel_x + 10, panel_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 100, 255),
                1,
            )
            panel_y += line_height - 5

            cv2.putText(
                result,
                f"Y: {control_y:+.3f}",
                (panel_x + 10, panel_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 100),
                1,
            )
            panel_y += line_height - 5

            cv2.putText(
                result,
                f"Z: {control_z:+.3f}",
                (panel_x + 10, panel_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 100, 0),
                1,
            )

        # Similarity score (if using DINOv2)
        if self.use_dinov2 and len(self.feature_similarities) > 0:
            sim_score = self.feature_similarities[-1]
            sim_color = (
                (0, 255, 0) if sim_score >= self.feature_threshold else (0, 165, 255)
            )
            cv2.putText(
                result,
                f"Feature Sim: {sim_score:.3f}",
                (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                sim_color,
                2,
            )

        return result

    def process_frame(self, frame):
        """Main processing pipeline"""
        self.frame_count += 1

        # Setup on first frame
        if self.image_center_x is None:
            self.setup_image_size(frame)

        # Update depth map (throttled)
        self.update_depth_map(frame)

        # Detect objects
        results = self.detect_objects(frame)

        # Select target
        target_box = self.select_target(frame, results)

        # Compute control signals
        control_x, control_y, control_z = self.compute_control_signals(target_box)

        # Visualize
        visualization = self.visualize_tracking(
            frame, target_box, control_x, control_y, control_z
        )

        # Generate plot image
        plot_img = self.generate_plot_image()

        return visualization, target_box, (control_x, control_y, control_z), plot_img

    def is_tracking_lost(self):
        """Check if tracking is lost"""
        return self.lost_track_counter > self.max_lost_frames

    def reset_tracking(self):
        """Reset all tracking state"""
        self.current_track_id = None
        self.target_features = None
        self.target_position = None
        self.target_depth_history.clear()
        self.tracked_positions.clear()
        self.lost_track_counter = 0
        self.feature_bank.clear()
        self.pid_x.reset()
        self.pid_y.reset()
        self.pid_z.reset()
        print("✓ Tracking reset")


def main():
    parser = argparse.ArgumentParser(
        description="Advanced Object Tracker with Depth Estimation"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Video source (0 for webcam, path to video file)",
    )
    parser.add_argument(
        "--model", type=str, default="yolo11n.pt", help="YOLO model path"
    )
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument(
        "--depth-model",
        type=str,
        default="midas",
        choices=["midas", "zoedepth"],
        help="Depth estimation model",
    )
    parser.add_argument(
        "--no-dinov2", action="store_true", help="Disable DINOv2 feature matching"
    )
    parser.add_argument(
        "--no-depth", action="store_true", help="Disable depth estimation"
    )
    parser.add_argument(
        "--feature-threshold",
        type=float,
        default=0.7,
        help="Feature similarity threshold",
    )
    parser.add_argument(
        "--target-class", type=int, default=None, help="Target class ID (None for any)"
    )
    parser.add_argument(
        "--similarity-mode",
        type=str,
        default="cls",
        choices=["cls", "patch", "multi"],
        help="Similarity computation mode",
    )
    parser.add_argument(
        "--update-interval",
        type=int,
        default=3,
        help="Feature update interval (frames)",
    )
    parser.add_argument(
        "--depth-interval", type=int, default=5, help="Depth update interval (frames)"
    )
    parser.add_argument("--output", type=str, default=None, help="Output video path")
    parser.add_argument(
        "--no-display", action="store_true", help="Disable display window"
    )

    args = parser.parse_args()

    # Initialize tracker
    print("Initializing Advanced Object Tracker...")
    tracker = AdvancedObjectTracker(
        model_path=args.model,
        conf_threshold=args.conf,
        use_dinov2=not args.no_dinov2,
        use_depth=not args.no_depth,
        depth_model=args.depth_model,
        feature_threshold=args.feature_threshold,
        target_class=args.target_class,
        similarity_mode=args.similarity_mode,
        update_interval=args.update_interval,
        depth_interval=args.depth_interval,
    )

    # Open video source
    source = args.source
    if source.isdigit():
        source = int(source)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open video source: {source}")
        return

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video source: {source}")
    print(f"Resolution: {width}x{height} @ {fps} FPS")

    # Setup video writer if output specified
    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
        print(f"Recording to: {args.output}")

    print("\nControls:")
    print("  'q' - Quit")
    print("  'r' - Reset tracking")
    print("  'd' - Toggle depth display")
    print("  's' - Save screenshot")
    print("\nStarting tracking...")

    show_depth = True
    frame_num = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("End of video or cannot read frame")
                break

            frame_num += 1

            # Process frame
            visualization, target_box, control_signals, plot_img = (
                tracker.process_frame(frame)
            )

            # Resize plot to match video width
            h_vis, w_vis = visualization.shape[:2]
            if plot_img.shape[1] != w_vis:
                plot_img = cv2.resize(plot_img, (w_vis, plot_img.shape[0]))

            # Stack vertically: video on top, graphs below
            combined = np.vstack([visualization, plot_img])

            # Write to output (need to create new writer with correct dimensions)
            if writer is not None:
                writer.write(combined)

            # Display
            if not args.no_display:
                cv2.imshow("Advanced Object Tracker", combined)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    print("Quit requested")
                    break
                elif key == ord("r"):
                    tracker.reset_tracking()
                elif key == ord("d"):
                    show_depth = not show_depth
                    print(f"Depth display: {'ON' if show_depth else 'OFF'}")
                elif key == ord("s"):
                    screenshot_path = f"screenshot_{frame_num}.jpg"
                    cv2.imwrite(screenshot_path, visualization)
                    print(f"Screenshot saved: {screenshot_path}")

            # Check if tracking is lost
            if tracker.is_tracking_lost():
                print("⚠ Tracking lost for too long, resetting...")
                tracker.reset_tracking()

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        # Cleanup
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

        # Print statistics
        print("\n=== Tracking Statistics ===")
        print(f"Total frames processed: {frame_num}")
        if tracker.fps_history:
            print(f"Average FPS: {np.mean(list(tracker.fps_history)):.2f}")
        if tracker.feature_similarities:
            print(
                f"Average similarity: {np.mean(list(tracker.feature_similarities)):.3f}"
            )
        if tracker.target_depth_history:
            print(f"Average depth: {np.mean(list(tracker.target_depth_history)):.2f}")
        print("=" * 30)


if __name__ == "__main__":
    main()
