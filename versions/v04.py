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


class FastDINOv2FeatureExtractor:
    """
    GPU-optimized DINOv2 feature extractor with batching
    """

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

        # Enable optimizations
        if self.device == "cuda":
            self.model = self.model.half()  # Use FP16 for 2x speedup
            torch.backends.cudnn.benchmark = True

        self.patch_size = self.model.patch_size
        self.embed_dim = self.model.embed_dim

        # Cache for preprocessing
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)

        if self.device == "cuda":
            self.mean = self.mean.half()
            self.std = self.std.half()

        print(
            f"DINOv2 loaded: patch_size={self.patch_size}, embed_dim={self.embed_dim}"
        )
        print(
            f"GPU optimization: {'FP16 enabled' if self.device == 'cuda' else 'CPU mode'}"
        )

    @torch.no_grad()
    def preprocess_batch(self, image_crops):
        """Batch preprocess multiple crops efficiently"""
        batch_tensors = []

        for crop in image_crops:
            if crop is None or crop.size == 0:
                continue

            # Resize
            img_resized = cv2.resize(crop, (224, 224))
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

            # Convert to tensor efficiently
            img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
            batch_tensors.append(img_tensor)

        if not batch_tensors:
            return None

        # Stack into batch
        batch = torch.stack(batch_tensors).to(self.device)

        # Use FP16 on GPU
        if self.device == "cuda":
            batch = batch.half()

        # Normalize
        batch = (batch - self.mean) / self.std

        return batch

    @torch.no_grad()
    def extract_features_batch(self, image_crops):
        """
        Extract features from multiple crops in one batch (GPU optimized)
        """
        batch = self.preprocess_batch(image_crops)
        if batch is None:
            return None

        # Single forward pass for entire batch
        features_dict = self.model.forward_features(batch)
        cls_tokens = features_dict["x_norm_clstoken"]  # [B, embed_dim]
        patch_tokens = features_dict[
            "x_norm_patchtokens"
        ]  # [B, num_patches, embed_dim]

        # Convert to FP32 for similarity computation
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
        """Extract features from single crop (optimized)"""
        if image_crop is None or image_crop.size == 0:
            return None

        # Resize and convert
        img_resized = cv2.resize(image_crop, (224, 224))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

        # Efficient tensor creation
        img_tensor = (
            torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        )
        img_tensor = img_tensor.to(self.device)

        if self.device == "cuda":
            img_tensor = img_tensor.half()

        # Normalize
        img_tensor = (img_tensor - self.mean) / self.std

        # Forward pass
        features_dict = self.model.forward_features(img_tensor)
        cls_token = features_dict["x_norm_clstoken"]
        patch_tokens = features_dict["x_norm_patchtokens"]

        # Convert back to FP32
        if self.device == "cuda":
            cls_token = cls_token.float()
            patch_tokens = patch_tokens.float()

        return {
            "cls_token": cls_token.cpu().numpy(),
            "patch_tokens": patch_tokens.cpu().numpy(),
        }

    def compute_similarity_gpu(self, features1, features2, mode="cls"):
        """
        GPU-accelerated similarity computation
        """
        if features1 is None or features2 is None:
            return 0.0

        if mode == "cls":
            # Fast CLS token similarity on GPU
            cls1 = torch.from_numpy(features1["cls_token"]).to(self.device)
            cls2 = torch.from_numpy(features2["cls_token"]).to(self.device)

            similarity = F.cosine_similarity(cls1, cls2, dim=-1)
            return float(similarity.cpu().item())

        elif mode == "patch":
            # GPU patch similarity
            patches1 = torch.from_numpy(features1["patch_tokens"][0]).to(self.device)
            patches2 = torch.from_numpy(features2["patch_tokens"][0]).to(self.device)

            # Normalize
            patches1 = F.normalize(patches1, p=2, dim=-1)
            patches2 = F.normalize(patches2, p=2, dim=-1)

            # Compute similarity matrix efficiently
            similarity_matrix = torch.mm(patches1, patches2.T)
            return float(similarity_matrix.mean().cpu().item())

        elif mode == "multi":
            # Combined similarity (60% CLS + 40% patch)
            cls_sim = self.compute_similarity_gpu(features1, features2, "cls")
            patch_sim = self.compute_similarity_gpu(features1, features2, "patch")
            return 0.6 * cls_sim + 0.4 * patch_sim

        return 0.0


class TemporalFeatureBank:
    """Lightweight temporal feature storage"""

    def __init__(self, max_size=20):  # Reduced from 30
        self.features = deque(maxlen=max_size)
        self.weights = deque(maxlen=max_size)

    def add(self, features, confidence=1.0):
        self.features.append(features)
        self.weights.append(confidence)

    def get_representative_features(self):
        if not self.features:
            return None

        # Use recent features (more efficient than weighted average)
        return self.features[-1]

    def clear(self):
        self.features.clear()
        self.weights.clear()


class OcclusionPredictor:
    """Lightweight motion prediction"""

    def __init__(self, history_size=5):  # Reduced from 10
        self.position_history = deque(maxlen=history_size)
        self.velocity_history = deque(maxlen=history_size)

    def update(self, position):
        if len(self.position_history) > 0:
            velocity = (
                position[0] - self.position_history[-1][0],
                position[1] - self.position_history[-1][1],
            )
            self.velocity_history.append(velocity)

        self.position_history.append(position)

    def predict_position(self):
        if len(self.position_history) < 2:
            return None

        avg_vx = np.mean([v[0] for v in self.velocity_history])
        avg_vy = np.mean([v[1] for v in self.velocity_history])

        last_pos = self.position_history[-1]
        return (last_pos[0] + avg_vx, last_pos[1] + avg_vy)

    def get_search_region(self, frame_shape, scale=1.5):  # Reduced scale
        predicted = self.predict_position()
        if predicted is None:
            return None

        search_size = 80 * scale  # Smaller search region
        x1 = max(0, int(predicted[0] - search_size))
        y1 = max(0, int(predicted[1] - search_size))
        x2 = min(frame_shape[1], int(predicted[0] + search_size))
        y2 = min(frame_shape[0], int(predicted[1] + search_size))

        return (x1, y1, x2, y2)

    def clear(self):
        self.position_history.clear()
        self.velocity_history.clear()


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
        self.errors_history = deque(maxlen=50)  # Reduced history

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


class FastObjectTracker:
    """
    GPU-optimized tracker with intelligent feature updates
    """

    def __init__(
        self,
        model_path="yolo11n.pt",
        conf_threshold=0.7,
        use_dinov2=True,
        feature_threshold=0.7,
        target_class=None,
        similarity_mode="cls",
        update_interval=5,
    ):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.target_class = target_class

        # DINOv2 setup
        self.use_dinov2 = use_dinov2
        self.feature_extractor = FastDINOv2FeatureExtractor() if use_dinov2 else None
        self.feature_threshold = feature_threshold
        self.similarity_mode = similarity_mode

        # Feature update throttling for speed
        self.update_interval = update_interval  # Update features every N frames
        self.frame_count = 0

        # Feature management
        self.feature_bank = TemporalFeatureBank(max_size=10)
        self.occlusion_predictor = OcclusionPredictor(history_size=5)

        # Target tracking
        self.image_center_x = None
        self.image_center_y = None
        self.current_track_id = None
        self.target_features = None
        self.target_position = None

        # PID controllers
        self.pid_x = PIDController(kp=0.1, ki=0.01, kd=0.05)
        self.pid_y = PIDController(kp=0.1, ki=0.01, kd=0.05)
        self.pid_z = PIDController(kp=0.05, ki=0.005, kd=0.02)

        # Tracking history
        self.tracked_positions = deque(maxlen=30)  # Reduced
        self.lost_track_counter = 0
        self.max_lost_frames = 15  # Reduced
        self.occlusion_mode = False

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
        """Extract image crop with minimal padding"""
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
        """Throttle feature updates for speed"""
        return self.frame_count % self.update_interval == 0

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
        """Fast feature-based target selection"""
        # Strategy 1: Find tracked ID
        if self.current_track_id is not None and results.boxes.id is not None:
            track_ids = results.boxes.id.int().cpu().tolist()
            if self.current_track_id in track_ids:
                idx = track_ids.index(self.current_track_id)
                box = results.boxes[idx]

                # Only verify features periodically for speed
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

        # Strategy 2: Feature-based re-identification
        if self.use_dinov2 and self.target_features is not None:
            return self._reidentify_target(frame, results)

        # Strategy 3: Confidence fallback
        return self._select_by_confidence(results)

    def _select_by_confidence(self, results):
        """Fast confidence-based selection"""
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
        """Fast batch re-identification"""
        if len(results.boxes) == 0:
            return None

        # Extract all crops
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

        # Batch feature extraction (much faster!)
        features_list = self.feature_extractor.extract_features_batch(crops)

        if features_list is None:
            return None

        # Find best match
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
            self.occlusion_predictor.update(self.target_position)

            self.lost_track_counter = 0

            if self.current_track_id is None and results.boxes.id is not None:
                self.current_track_id = int(box.id.item())

        return box

    def compute_control_signals(self, box):
        if box is None:
            return None, None, None

        xyxy = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = xyxy

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        width = x2 - x1
        height = y2 - y1
        target_size = math.sqrt(width * height)

        self.tracked_positions.append((center_x, center_y))

        control_x = self.pid_x.compute(self.image_center_x, center_x)
        control_y = self.pid_y.compute(self.image_center_y, center_y)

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

    def visualize_tracking(self, frame, box, control_x, control_y, control_z):
        result = frame.copy()

        # Calculate and display FPS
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

        # Display info
        y_offset = 30
        cv2.putText(
            result,
            f"Control X: {control_x:.2f}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2,
        )
        y_offset += 25
        cv2.putText(
            result,
            f"Control Y: {control_y:.2f}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        y_offset += 25
        cv2.putText(
            result,
            f"Control Z: {control_z:.2f}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )
        y_offset += 25

        # Feature similarity
        if self.use_dinov2 and len(self.feature_similarities) > 0:
            recent_sim = self.feature_similarities[-1]
            cv2.putText(
                result,
                f"Similarity: {recent_sim:.3f}",
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2,
            )
            y_offset += 25

        # Mode indicator
        mode_text = (
            f"Mode: {self.similarity_mode.upper()} | Update: 1/{self.update_interval}"
        )
        cv2.putText(
            result,
            mode_text,
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )

        # Class and ID
        if hasattr(box, "cls"):
            cls = int(box.cls.item())
            conf = float(box.conf.item())
            class_name = self.model.names[cls]
            label = f"{class_name} {conf:.2f}"
            cv2.putText(
                result,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        if hasattr(box, "id") and box.id is not None:
            track_id = int(box.id.item())
            cv2.putText(
                result,
                f"ID: {track_id}",
                (x2 - 60, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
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
        self.lost_track_counter = 0
        self.frame_count = 0
        self.feature_bank.clear()
        self.occlusion_predictor.clear()
        self.pid_x.reset()
        self.pid_y.reset()
        self.pid_z.reset()
        print("✓ Tracking reset")


def main():
    parser = argparse.ArgumentParser(
        description="GPU-Optimized PID tracking with DINOv2"
    )
    parser.add_argument("--video", type=str, default=None, help="Path to input video")
    parser.add_argument("--webcam", action="store_true", help="Use webcam")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="YOLO model")
    parser.add_argument("--class-id", type=int, default=None, help="Target class ID")
    parser.add_argument("--conf", type=float, default=0.3, help="Detection confidence")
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
        help="Feature similarity mode (cls=fastest)",
    )
    parser.add_argument(
        "--update-interval",
        type=int,
        default=3,
        help="Feature update interval (lower=more accurate, higher=faster)",
    )
    parser.add_argument("--kp", type=float, default=0.1, help="Proportional gain")
    parser.add_argument("--ki", type=float, default=0.01, help="Integral gain")
    parser.add_argument("--kd", type=float, default=0.05, help="Derivative gain")
    parser.add_argument("--output", type=str, default=None, help="Output video path")
    args = parser.parse_args()

    # Check GPU availability
    if torch.cuda.is_available():
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        print(f"✓ CUDA Version: {torch.version.cuda}")
        print(
            f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
        )
    else:
        print("⚠ Warning: GPU not available, running on CPU (will be slower)")

    # Initialize tracker
    tracker = FastObjectTracker(
        model_path=args.model,
        conf_threshold=args.conf,
        use_dinov2=args.use_dinov2,
        feature_threshold=args.feature_threshold,
        target_class=args.class_id,
        similarity_mode=args.similarity_mode,
        update_interval=args.update_interval,
    )

    # Tune PID
    tracker.pid_x.tune(kp=args.kp, ki=args.ki, kd=args.kd)
    tracker.pid_y.tune(kp=args.kp, ki=args.ki, kd=args.kd)
    tracker.pid_z.tune(kp=args.kp / 2, ki=args.ki / 2, kd=args.kd / 2)

    # Open video source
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

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    tracker.setup_image_size(np.zeros((height, width, 3), dtype=np.uint8))

    # Output writer
    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    print("=" * 70)
    print("🚀 GPU-Optimized PID Tracking with DINOv2")
    print("=" * 70)
    print(f"DINOv2: {'✓ ENABLED' if args.use_dinov2 else '✗ DISABLED'}")
    print(f"Similarity Mode: {args.similarity_mode.upper()} (cls=fastest, multi=best)")
    print(f"Feature Update Interval: Every {args.update_interval} frames")
    print(f"Feature Threshold: {args.feature_threshold}")
    print(f"PID: Kp={args.kp}, Ki={args.ki}, Kd={args.kd}")
    print(f"Optimizations: FP16, Batch Processing, Feature Throttling")
    print("=" * 70)
    print("\nControls:")
    print("  'q' - Quit")
    print("  'r' - Reset tracking")
    print("  '+' - Increase PID gains")
    print("  '-' - Decrease PID gains")
    print("  'm' - Cycle similarity mode (cls→patch→multi)")
    print("  'f' - Toggle faster mode (increase update interval)")
    print("  's' - Toggle slower mode (decrease update interval)")
    print("=" * 70)

    # Performance tracking
    processing_times = deque(maxlen=100)

    # Main loop
    similarity_modes = ["cls", "patch", "multi"]

    try:
        while True:
            start_time = time.time()

            ret, frame = cap.read()
            if not ret:
                break

            tracker.frame_count += 1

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
                frame, target_box, control_x, control_y, control_z
            )

            # Calculate processing time
            processing_time = time.time() - start_time
            processing_times.append(processing_time)

            # Display performance info
            avg_processing_time = np.mean(list(processing_times))
            theoretical_fps = (
                1.0 / avg_processing_time if avg_processing_time > 0 else 0
            )

            cv2.putText(
                viz,
                f"Processing: {processing_time * 1000:.1f}ms ({theoretical_fps:.1f} FPS)",
                (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

            cv2.imshow("GPU-Optimized Tracking", viz)

            if writer is not None:
                writer.write(viz)

            # Handle keyboard input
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
                print(f"PID gains increased: Kp={tracker.pid_x.kp:.4f}")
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
                print(f"PID gains decreased: Kp={tracker.pid_x.kp:.4f}")
            elif key == ord("m"):
                current_idx = similarity_modes.index(tracker.similarity_mode)
                tracker.similarity_mode = similarity_modes[
                    (current_idx + 1) % len(similarity_modes)
                ]
                print(f"Similarity mode: {tracker.similarity_mode.upper()}")
            elif key == ord("f"):
                tracker.update_interval = min(tracker.update_interval + 1, 10)
                print(
                    f"Update interval increased to {tracker.update_interval} (faster)"
                )
            elif key == ord("s"):
                tracker.update_interval = max(tracker.update_interval - 1, 1)
                print(
                    f"Update interval decreased to {tracker.update_interval} (more accurate)"
                )

    except KeyboardInterrupt:
        print("\n✓ Interrupted by user")

    finally:
        # Cleanup
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

        # Print statistics
        print("\n" + "=" * 70)
        print("Session Statistics:")
        print("=" * 70)
        print(f"Total Frames: {tracker.frame_count}")
        if processing_times:
            avg_time = np.mean(list(processing_times))
            print(f"Avg Processing Time: {avg_time * 1000:.1f}ms")
            print(f"Avg FPS: {1.0 / avg_time:.1f}")
        if tracker.feature_similarities:
            avg_sim = np.mean(list(tracker.feature_similarities))
            print(f"Avg Feature Similarity: {avg_sim:.3f}")
        print("=" * 70)
        print("✓ Tracking session ended")


if __name__ == "__main__":
    main()
