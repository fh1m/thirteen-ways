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
from scipy.optimize import linear_sum_assignment


class DINOv2FeatureExtractor:
    """
    Advanced DINOv2 feature extractor with multiple feature extraction modes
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

        self.patch_size = self.model.patch_size
        self.embed_dim = self.model.embed_dim

        print(
            f"DINOv2 loaded: patch_size={self.patch_size}, embed_dim={self.embed_dim}"
        )

    def preprocess(self, image_crop):
        """Preprocess image crop for DINOv2"""
        size = 224
        img_resized = cv2.resize(image_crop, (size, size))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

        img_normalized = img_rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_normalized = (img_normalized - mean) / std

        img_tensor = (
            torch.from_numpy(img_normalized).permute(2, 0, 1).unsqueeze(0).float()
        )
        return img_tensor.to(self.device)

    def extract_features(self, image_crop, return_attention=False):
        """
        Extract comprehensive DINOv2 features

        Args:
            image_crop: Image crop to process
            return_attention: Whether to return attention maps
        """
        if image_crop is None or image_crop.size == 0:
            return None

        with torch.no_grad():
            img_tensor = self.preprocess(image_crop)

            # Get all features
            features_dict = self.model.forward_features(img_tensor)
            cls_token = features_dict["x_norm_clstoken"]
            patch_tokens = features_dict["x_norm_patchtokens"]

            # Get intermediate layer features for multi-scale representation
            try:
                # Access intermediate blocks for hierarchical features
                intermediate_features = []
                for i, block in enumerate(self.model.blocks):
                    if i % 3 == 0:  # Sample every 3rd block
                        block_output = block(
                            img_tensor if i == 0 else intermediate_features[-1]
                        )
                        intermediate_features.append(block_output)
            except:
                intermediate_features = None

            result = {
                "cls_token": cls_token.cpu().numpy(),
                "patch_tokens": patch_tokens.cpu().numpy(),
                "img_tensor": img_tensor.cpu(),
                "intermediate_features": intermediate_features,
            }

            # Extract attention maps if requested
            if return_attention:
                attention_maps = self.get_attention_maps(img_tensor)
                result["attention"] = attention_maps

            return result

    def get_attention_maps(self, img_tensor):
        """Extract attention maps from last layer"""
        with torch.no_grad():
            # Get attention from last layer
            attentions = []

            def hook_fn(module, input, output):
                attentions.append(output)

            # Register hook on last attention layer
            hook = self.model.blocks[-1].attn.qkv.register_forward_hook(hook_fn)
            _ = self.model(img_tensor)
            hook.remove()

            if attentions:
                return attentions[0].cpu().numpy()
        return None

    def extract_spatial_features(self, image_crop, grid_size=(4, 4)):
        """
        Extract features from spatial grid for part-based matching
        """
        if image_crop is None or image_crop.size == 0:
            return None

        h, w = image_crop.shape[:2]
        grid_h, grid_w = grid_size
        cell_h, cell_w = h // grid_h, w // grid_w

        spatial_features = []
        for i in range(grid_h):
            for j in range(grid_w):
                y1, y2 = i * cell_h, (i + 1) * cell_h
                x1, x2 = j * cell_w, (j + 1) * cell_w
                cell = image_crop[y1:y2, x1:x2]

                with torch.no_grad():
                    img_tensor = self.preprocess(cell)
                    features = self.model.forward_features(img_tensor)
                    cls_token = features["x_norm_clstoken"].cpu().numpy()
                    spatial_features.append(cls_token.flatten())

        return np.array(spatial_features)

    def compute_similarity(self, features1, features2, mode="cls"):
        """
        Compute similarity with multiple modes

        Args:
            mode: 'cls' (global), 'patch' (dense), 'spatial' (part-based), 'multi' (all)
        """
        if features1 is None or features2 is None:
            return 0.0

        if mode == "cls":
            return self._cosine_similarity(
                features1["cls_token"].flatten(), features2["cls_token"].flatten()
            )
        elif mode == "patch":
            return self._patch_similarity(features1, features2)
        elif mode == "spatial":
            return self._spatial_similarity(features1, features2)
        elif mode == "multi":
            # Combine multiple similarities
            cls_sim = self._cosine_similarity(
                features1["cls_token"].flatten(), features2["cls_token"].flatten()
            )
            patch_sim = self._patch_similarity(features1, features2)
            return 0.6 * cls_sim + 0.4 * patch_sim

        return 0.0

    def _cosine_similarity(self, vec1, vec2):
        """Cosine similarity between two vectors"""
        return float(
            np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-8)
        )

    def _patch_similarity(self, features1, features2):
        """Dense patch-level similarity"""
        patches1 = features1["patch_tokens"][0]
        patches2 = features2["patch_tokens"][0]

        patches1_norm = patches1 / (
            np.linalg.norm(patches1, axis=1, keepdims=True) + 1e-8
        )
        patches2_norm = patches2 / (
            np.linalg.norm(patches2, axis=1, keepdims=True) + 1e-8
        )

        similarity_matrix = np.dot(patches1_norm, patches2_norm.T)
        return float(np.mean(similarity_matrix))

    def _spatial_similarity(self, features1, features2):
        """Part-based spatial similarity"""
        if "spatial_features" not in features1 or "spatial_features" not in features2:
            return 0.0

        spatial1 = features1["spatial_features"]
        spatial2 = features2["spatial_features"]

        similarities = [
            self._cosine_similarity(s1, s2) for s1, s2 in zip(spatial1, spatial2)
        ]
        return float(np.mean(similarities))

    def compute_dense_similarity_map(self, features1, features2):
        """
        Compute dense similarity map for visualization
        """
        if features1 is None or features2 is None:
            return None

        patches1 = features1["patch_tokens"][0]
        patches2 = features2["patch_tokens"][0]

        patches1_norm = patches1 / (
            np.linalg.norm(patches1, axis=1, keepdims=True) + 1e-8
        )
        patches2_norm = patches2 / (
            np.linalg.norm(patches2, axis=1, keepdims=True) + 1e-8
        )

        similarity_matrix = np.dot(patches1_norm, patches2_norm.T)

        # Reshape to 2D grid
        num_patches = int(np.sqrt(patches1.shape[0]))
        similarity_map = similarity_matrix.reshape(num_patches, num_patches, -1).mean(
            axis=2
        )

        return similarity_map


class TemporalFeatureBank:
    """
    Maintains a temporal bank of features for robust long-term tracking
    """

    def __init__(self, max_size=30, update_threshold=0.8):
        self.features = deque(maxlen=max_size)
        self.weights = deque(maxlen=max_size)
        self.update_threshold = update_threshold

    def add(self, features, confidence=1.0):
        """Add features to the bank"""
        self.features.append(features)
        self.weights.append(confidence)

    def get_representative_features(self):
        """Get weighted average of features"""
        if not self.features:
            return None

        # Weight recent features more heavily
        total_weight = sum(self.weights)
        if total_weight == 0:
            return self.features[-1]

        weighted_cls = np.zeros_like(self.features[-1]["cls_token"])
        for feat, weight in zip(self.features, self.weights):
            weighted_cls += feat["cls_token"] * (weight / total_weight)

        result = self.features[-1].copy()
        result["cls_token"] = weighted_cls
        return result

    def should_update(self, new_features, current_features):
        """Decide if we should update the bank"""
        if current_features is None:
            return True

        from numpy.linalg import norm

        new_cls = new_features["cls_token"].flatten()
        curr_cls = current_features["cls_token"].flatten()

        similarity = np.dot(new_cls, curr_cls) / (norm(new_cls) * norm(curr_cls) + 1e-8)
        return similarity > self.update_threshold

    def clear(self):
        """Clear the bank"""
        self.features.clear()
        self.weights.clear()


class OcclusionPredictor:
    """
    Predict target location during occlusions using motion model + features
    """

    def __init__(self, history_size=10):
        self.position_history = deque(maxlen=history_size)
        self.velocity_history = deque(maxlen=history_size)
        self.feature_history = deque(maxlen=history_size)

    def update(self, position, features):
        """Update history"""
        if len(self.position_history) > 0:
            velocity = (
                position[0] - self.position_history[-1][0],
                position[1] - self.position_history[-1][1],
            )
            self.velocity_history.append(velocity)

        self.position_history.append(position)
        self.feature_history.append(features)

    def predict_position(self):
        """Predict next position using motion model"""
        if len(self.position_history) < 2:
            return None

        # Use average velocity
        avg_vx = np.mean([v[0] for v in self.velocity_history])
        avg_vy = np.mean([v[1] for v in self.velocity_history])

        last_pos = self.position_history[-1]
        predicted = (last_pos[0] + avg_vx, last_pos[1] + avg_vy)

        return predicted

    def get_search_region(self, frame_shape, scale=2.0):
        """Get search region for occluded target"""
        predicted = self.predict_position()
        if predicted is None:
            return None

        # Define search region
        search_size = 100 * scale
        x1 = max(0, int(predicted[0] - search_size))
        y1 = max(0, int(predicted[1] - search_size))
        x2 = min(frame_shape[1], int(predicted[0] + search_size))
        y2 = min(frame_shape[0], int(predicted[1] + search_size))

        return (x1, y1, x2, y2)

    def clear(self):
        """Clear history"""
        self.position_history.clear()
        self.velocity_history.clear()
        self.feature_history.clear()


class PIDController:
    """PID Controller for smooth object tracking"""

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
        self.output_history = deque(maxlen=100)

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
        self.output_history.append(output)

        return output

    def reset(self):
        self.previous_error = 0
        self.integral = 0
        self.last_time = time.time()
        self.errors_history.clear()
        self.output_history.clear()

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
    Advanced object tracking with comprehensive DINOv2 features
    """

    def __init__(
        self,
        model_path="yolo11n.pt",
        conf_threshold=0.7,
        use_dinov2=True,
        feature_threshold=0.7,
        target_class=None,
        similarity_mode="multi",
        use_temporal_bank=True,
        use_occlusion_prediction=True,
    ):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.target_class = target_class

        # DINOv2 setup
        self.use_dinov2 = use_dinov2
        self.feature_extractor = DINOv2FeatureExtractor() if use_dinov2 else None
        self.feature_threshold = feature_threshold
        self.similarity_mode = similarity_mode

        # Advanced features
        self.use_temporal_bank = use_temporal_bank
        self.use_occlusion_prediction = use_occlusion_prediction

        # Feature management
        self.feature_bank = TemporalFeatureBank() if use_temporal_bank else None
        self.occlusion_predictor = (
            OcclusionPredictor() if use_occlusion_prediction else None
        )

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
        self.tracked_positions = deque(maxlen=60)
        self.lost_track_counter = 0
        self.max_lost_frames = 30
        self.occlusion_mode = False

        # Performance metrics
        self.feature_similarities = deque(maxlen=100)
        self.tracking_confidence = deque(maxlen=100)

        # Multi-object tracking
        self.all_tracks = {}  # Store features for all detected objects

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
        """Extract image crop from bounding box with padding"""
        xyxy = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = map(int, xyxy)

        # Add padding for better feature extraction
        padding = 10
        h, w = frame.shape[:2]
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)

        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]
        return crop

    def update_target_features(self, frame, box, confidence=1.0):
        """Update target features with temporal banking"""
        if not self.use_dinov2 or self.feature_extractor is None:
            return

        crop = self.extract_crop(frame, box)
        if crop is not None:
            features = self.feature_extractor.extract_features(crop)
            if features is not None:
                # Add spatial features
                spatial_features = self.feature_extractor.extract_spatial_features(crop)
                if spatial_features is not None:
                    features["spatial_features"] = spatial_features

                # Update temporal bank
                if self.use_temporal_bank and self.feature_bank is not None:
                    if self.feature_bank.should_update(features, self.target_features):
                        self.feature_bank.add(features, confidence)
                        self.target_features = (
                            self.feature_bank.get_representative_features()
                        )
                    else:
                        print("Feature drift detected, not updating bank")
                else:
                    self.target_features = features

    def update_occlusion_predictor(self, position, features):
        """Update occlusion predictor"""
        if self.use_occlusion_prediction and self.occlusion_predictor is not None:
            self.occlusion_predictor.update(position, features)

    def select_target_advanced(self, frame, results):
        """
        Advanced target selection with multiple strategies
        """
        # Strategy 1: Try to find tracked ID with feature verification
        if self.current_track_id is not None and results.boxes.id is not None:
            track_ids = results.boxes.id.int().cpu().tolist()
            if self.current_track_id in track_ids:
                idx = track_ids.index(self.current_track_id)
                box = results.boxes[idx]

                # Verify with features
                if self.use_dinov2 and self.target_features is not None:
                    crop = self.extract_crop(frame, box)
                    if crop is not None:
                        current_features = self.feature_extractor.extract_features(crop)

                        # Add spatial features for comparison
                        spatial_features = (
                            self.feature_extractor.extract_spatial_features(crop)
                        )
                        if spatial_features is not None:
                            current_features["spatial_features"] = spatial_features

                        similarity = self.feature_extractor.compute_similarity(
                            self.target_features,
                            current_features,
                            mode=self.similarity_mode,
                        )
                        self.feature_similarities.append(similarity)
                        self.tracking_confidence.append(float(box.conf.item()))

                        if similarity < self.feature_threshold:
                            print(
                                f"⚠ Low similarity ({similarity:.3f}), re-identifying..."
                            )
                            return self._reidentify_target_advanced(frame, results)

                self.lost_track_counter = 0
                self.occlusion_mode = False
                return box

        # Strategy 2: Occlusion handling - predict and search
        if self.use_occlusion_prediction and self.lost_track_counter > 0:
            predicted_box = self._search_in_predicted_region(frame, results)
            if predicted_box is not None:
                print(f"✓ Recovered from occlusion using prediction")
                self.occlusion_mode = False
                return predicted_box
            else:
                self.occlusion_mode = True

        # Strategy 3: Feature-based re-identification
        if self.use_dinov2 and self.target_features is not None:
            return self._reidentify_target_advanced(frame, results)

        # Strategy 4: Fallback to confidence
        return self._select_by_confidence(results)

    def _search_in_predicted_region(self, frame, results):
        """Search for target in predicted region during occlusion"""
        if self.occlusion_predictor is None:
            return None

        search_region = self.occlusion_predictor.get_search_region(frame.shape)
        if search_region is None:
            return None

        x1, y1, x2, y2 = search_region

        # Find detections in search region
        best_box = None
        best_score = -1

        for box in results.boxes:
            xyxy = box.xyxy.cpu().numpy()[0]
            bx1, by1, bx2, by2 = xyxy
            center_x = (bx1 + bx2) / 2
            center_y = (by1 + by2) / 2

            # Check if in search region
            if x1 <= center_x <= x2 and y1 <= center_y <= y2:
                crop = self.extract_crop(frame, box)
                if crop is not None:
                    features = self.feature_extractor.extract_features(crop)
                    similarity = self.feature_extractor.compute_similarity(
                        self.target_features, features, mode=self.similarity_mode
                    )

                    if similarity > best_score:
                        best_score = similarity
                        best_box = box

        if best_box is not None and best_score > self.feature_threshold * 0.8:
            return best_box

        return None

    def _select_by_confidence(self, results):
        """Select target by confidence only"""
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

    def _reidentify_target_advanced(self, frame, results):
        """
        Advanced re-identification using Hungarian algorithm for matching
        """
        if len(results.boxes) == 0:
            return None

        candidates = []

        for box in results.boxes:
            if self.target_class is not None:
                cls = int(box.cls.item())
                if cls != self.target_class:
                    continue

            crop = self.extract_crop(frame, box)
            if crop is not None:
                features = self.feature_extractor.extract_features(crop)
                spatial_features = self.feature_extractor.extract_spatial_features(crop)
                if spatial_features is not None:
                    features["spatial_features"] = spatial_features

                # Compute multiple similarities
                cls_sim = self.feature_extractor.compute_similarity(
                    self.target_features, features, mode="cls"
                )
                patch_sim = self.feature_extractor.compute_similarity(
                    self.target_features, features, mode="patch"
                )

                conf = float(box.conf.item())

                # Combined score: features (70%) + confidence (30%)
                combined_score = 0.4 * cls_sim + 0.3 * patch_sim + 0.3 * conf

                candidates.append(
                    {
                        "box": box,
                        "score": combined_score,
                        "cls_sim": cls_sim,
                        "patch_sim": patch_sim,
                        "features": features,
                    }
                )

        if not candidates:
            return None

        # Select best candidate
        best_candidate = max(candidates, key=lambda x: x["score"])

        if best_candidate["score"] > 0.5:
            if results.boxes.id is not None:
                self.current_track_id = int(best_candidate["box"].id.item())

            print(
                f"✓ Re-identified: score={best_candidate['score']:.3f}, "
                f"cls_sim={best_candidate['cls_sim']:.3f}, "
                f"patch_sim={best_candidate['patch_sim']:.3f}"
            )

            return best_candidate["box"]

        return None

    def select_target(self, frame, results):
        """Main target selection logic"""
        if self.use_dinov2:
            box = self.select_target_advanced(frame, results)
        else:
            box = self._select_by_confidence(results)

        if box is None:
            self.lost_track_counter += 1
        else:
            # Update tracking
            xyxy = box.xyxy.cpu().numpy()[0]
            center_x = (xyxy[0] + xyxy[2]) / 2
            center_y = (xyxy[1] + xyxy[3]) / 2
            self.target_position = (center_x, center_y)

            # Update features and predictor
            confidence = float(box.conf.item())
            self.update_target_features(frame, box, confidence)

            if self.use_occlusion_prediction:
                features = self.target_features if self.target_features else None
                self.update_occlusion_predictor(self.target_position, features)

            self.lost_track_counter = 0

            # Initialize on first detection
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

    def visualize_tracking(self, frame, box, control_x, control_y, control_z):
        result = frame.copy()

        # Show occlusion mode
        if self.occlusion_mode:
            cv2.putText(
                result,
                "OCCLUSION MODE - PREDICTING",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )

            # Draw predicted region
            if self.use_occlusion_prediction and self.occlusion_predictor:
                search_region = self.occlusion_predictor.get_search_region(frame.shape)
                if search_region:
                    x1, y1, x2, y2 = search_region
                    cv2.rectangle(result, (x1, y1), (x2, y2), (255, 0, 255), 2)
                    cv2.putText(
                        result,
                        "Search Region",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 0, 255),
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

        # Draw bounding box with color based on tracking quality
        xyxy = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = map(int, xyxy)

        box_color = (0, 255, 0)  # Green by default
        if self.use_dinov2 and len(self.feature_similarities) > 0:
            recent_sim = self.feature_similarities[-1]
            if recent_sim < self.feature_threshold:
                box_color = (0, 165, 255)  # Orange for low similarity
            elif recent_sim > 0.9:
                box_color = (0, 255, 0)  # Bright green for high confidence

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

        # Draw trajectory with gradient
        for i in range(1, len(self.tracked_positions)):
            alpha = i / len(self.tracked_positions)
            color = (0, int(255 * alpha), int(255 * (1 - alpha)))
            prev_pos = self.tracked_positions[i - 1]
            curr_pos = self.tracked_positions[i]
            cv2.line(
                result,
                (int(prev_pos[0]), int(prev_pos[1])),
                (int(curr_pos[0]), int(curr_pos[1])),
                color,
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

        # Display comprehensive info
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

        # Display feature similarities
        if self.use_dinov2 and len(self.feature_similarities) > 0:
            recent_sim = self.feature_similarities[-1]
            avg_sim = np.mean(list(self.feature_similarities))
            cv2.putText(
                result,
                f"Feat Sim: {recent_sim:.3f} (avg: {avg_sim:.3f})",
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2,
            )
            y_offset += 25

        # Display tracking confidence
        if len(self.tracking_confidence) > 0:
            avg_conf = np.mean(list(self.tracking_confidence))
            cv2.putText(
                result,
                f"Confidence: {avg_conf:.3f}",
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )
            y_offset += 25

        # Display mode indicators
        mode_text = f"Mode: {self.similarity_mode.upper()}"
        if self.use_temporal_bank:
            mode_text += " | TEMPORAL"
        if self.use_occlusion_prediction:
            mode_text += " | PRED"
        cv2.putText(
            result,
            mode_text,
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        y_offset += 25

        # Display class and ID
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

    def visualize_feature_similarity_heatmap(self, frame, box):
        """
        Visualize dense feature similarity as heatmap overlay
        """
        if not self.use_dinov2 or self.target_features is None or box is None:
            return None

        crop = self.extract_crop(frame, box)
        if crop is None:
            return None

        current_features = self.feature_extractor.extract_features(crop)
        similarity_map = self.feature_extractor.compute_dense_similarity_map(
            self.target_features, current_features
        )

        if similarity_map is None:
            return None

        # Resize to match crop size
        similarity_map_resized = cv2.resize(
            similarity_map, (crop.shape[1], crop.shape[0])
        )

        # Convert to heatmap
        heatmap = cv2.applyColorMap(
            (similarity_map_resized * 255).astype(np.uint8), cv2.COLORMAP_JET
        )

        # Blend with original crop
        overlay = cv2.addWeighted(crop, 0.6, heatmap, 0.4, 0)

        return overlay

    def create_info_panel(self, frame_shape):
        """
        Create information panel with graphs and metrics
        """
        height, width = 250, frame_shape[1]
        panel = np.ones((height, width, 3), dtype=np.uint8) * 240

        # Draw similarity graph
        if len(self.feature_similarities) > 1:
            graph_h, graph_w = 100, width - 40
            graph_y, graph_x = 20, 20

            # Draw graph background
            cv2.rectangle(
                panel,
                (graph_x, graph_y),
                (graph_x + graph_w, graph_y + graph_h),
                (255, 255, 255),
                -1,
            )
            cv2.rectangle(
                panel,
                (graph_x, graph_y),
                (graph_x + graph_w, graph_y + graph_h),
                (0, 0, 0),
                1,
            )

            # Draw threshold line
            threshold_y = graph_y + int((1 - self.feature_threshold) * graph_h)
            cv2.line(
                panel,
                (graph_x, threshold_y),
                (graph_x + graph_w, threshold_y),
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

            # Draw similarity values
            points = []
            sims = list(self.feature_similarities)
            for i, sim in enumerate(sims):
                x = graph_x + int((i / len(sims)) * graph_w)
                y = graph_y + int((1 - sim) * graph_h)
                points.append((x, y))

            for i in range(1, len(points)):
                cv2.line(panel, points[i - 1], points[i], (0, 128, 255), 2, cv2.LINE_AA)

            # Labels
            cv2.putText(
                panel,
                "Feature Similarity Over Time",
                (graph_x, graph_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
            )
            cv2.putText(
                panel,
                "1.0",
                (graph_x - 25, graph_y + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 0),
                1,
            )
            cv2.putText(
                panel,
                "0.0",
                (graph_x - 25, graph_y + graph_h),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 0),
                1,
            )

        # Draw statistics
        stats_y = 140
        if len(self.feature_similarities) > 0:
            avg_sim = np.mean(list(self.feature_similarities))
            min_sim = np.min(list(self.feature_similarities))
            max_sim = np.max(list(self.feature_similarities))
            std_sim = np.std(list(self.feature_similarities))

            cv2.putText(
                panel,
                f"Statistics:",
                (20, stats_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2,
            )
            stats_y += 25
            cv2.putText(
                panel,
                f"Avg: {avg_sim:.3f}  Min: {min_sim:.3f}  Max: {max_sim:.3f}  Std: {std_sim:.3f}",
                (20, stats_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
            )

        # Draw status indicators
        status_y = stats_y + 30
        if self.use_temporal_bank and self.feature_bank:
            bank_size = len(self.feature_bank.features)
            cv2.putText(
                panel,
                f"Temporal Bank: {bank_size} frames",
                (20, status_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 100, 0),
                1,
            )
            status_y += 20

        if self.use_occlusion_prediction and self.occlusion_predictor:
            pred_history = len(self.occlusion_predictor.position_history)
            cv2.putText(
                panel,
                f"Motion History: {pred_history} frames",
                (20, status_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 100, 0),
                1,
            )
            status_y += 20

        cv2.putText(
            panel,
            f"Lost Frames: {self.lost_track_counter}",
            (20, status_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0) if self.lost_track_counter > 0 else (0, 100, 0),
            1,
        )

        return panel

    def reset_tracking(self):
        """Reset all tracking state"""
        self.tracked_positions.clear()
        self.current_track_id = None
        self.target_features = None
        self.target_position = None
        self.feature_similarities.clear()
        self.tracking_confidence.clear()
        self.lost_track_counter = 0
        self.occlusion_mode = False
        self.all_tracks.clear()

        if self.feature_bank:
            self.feature_bank.clear()
        if self.occlusion_predictor:
            self.occlusion_predictor.clear()

        self.pid_x.reset()
        self.pid_y.reset()
        self.pid_z.reset()
        print("✓ Tracking reset - all systems cleared")


def main():
    parser = argparse.ArgumentParser(description="Advanced PID tracking with DINOv2")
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
        default="multi",
        choices=["cls", "patch", "spatial", "multi"],
        help="Feature similarity mode",
    )
    parser.add_argument(
        "--temporal-bank",
        action="store_true",
        default=True,
        help="Use temporal feature banking",
    )
    parser.add_argument(
        "--occlusion-predict",
        action="store_true",
        default=True,
        help="Use occlusion prediction",
    )
    parser.add_argument("--kp", type=float, default=0.1, help="Proportional gain")
    parser.add_argument("--ki", type=float, default=0.01, help="Integral gain")
    parser.add_argument("--kd", type=float, default=0.05, help="Derivative gain")
    parser.add_argument("--output", type=str, default=None, help="Output video path")
    parser.add_argument(
        "--show-heatmap", action="store_true", help="Show feature similarity heatmap"
    )
    args = parser.parse_args()

    # Initialize tracker
    tracker = AdvancedObjectTracker(
        model_path=args.model,
        conf_threshold=args.conf,
        use_dinov2=args.use_dinov2,
        feature_threshold=args.feature_threshold,
        target_class=args.class_id,
        similarity_mode=args.similarity_mode,
        use_temporal_bank=args.temporal_bank,
        use_occlusion_prediction=args.occlusion_predict,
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
        output_height = height + 250  # Add info panel
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, output_height))

    print("=" * 70)
    print("🚀 Advanced PID Tracking with DINOv2")
    print("=" * 70)
    print(f"DINOv2: {'✓ ENABLED' if args.use_dinov2 else '✗ DISABLED'}")
    print(f"Similarity Mode: {args.similarity_mode.upper()}")
    print(f"Temporal Banking: {'✓' if args.temporal_bank else '✗'}")
    print(f"Occlusion Prediction: {'✓' if args.occlusion_predict else '✗'}")
    print(f"Feature Threshold: {args.feature_threshold}")
    print(f"PID: Kp={args.kp}, Ki={args.ki}, Kd={args.kd}")
    print("=" * 70)
    print("\nControls:")
    print("  'q' - Quit")
    print("  'r' - Reset tracking")
    print("  '+' - Increase PID gains")
    print("  '-' - Decrease PID gains")
    print("  't' - Toggle temporal banking")
    print("  'p' - Toggle occlusion prediction")
    print("  'm' - Cycle similarity mode")
    print("=" * 70)

    # Main loop
    frame_count = 0
    similarity_modes = ["cls", "patch", "spatial", "multi"]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Detect and track
        results = tracker.detect_objects(frame)
        target_box = tracker.select_target(frame, results)

        if target_box is not None:
            control_x, control_y, control_z = tracker.compute_control_signals(
                target_box
            )
        else:
            control_x, control_y, control_z = 0, 0, 0

        # Visualize main tracking
        viz = tracker.visualize_tracking(
            frame, target_box, control_x, control_y, control_z
        )

        # Create info panel
        info_panel = tracker.create_info_panel(frame.shape)

        # Combine visualizations
        combined = np.vstack([viz, info_panel])

        # Show heatmap in separate window if requested
        if args.show_heatmap and target_box is not None:
            heatmap = tracker.visualize_feature_similarity_heatmap(frame, target_box)
            if heatmap is not None:
                cv2.imshow("Feature Similarity Heatmap", heatmap)

        cv2.imshow("Advanced PID Tracking with DINOv2", combined)

        if writer is not None:
            writer.write(combined)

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
        elif key == ord("t"):
            tracker.use_temporal_bank = not tracker.use_temporal_bank
            print(
                f"Temporal banking: {'✓ ON' if tracker.use_temporal_bank else '✗ OFF'}"
            )
        elif key == ord("p"):
            tracker.use_occlusion_prediction = not tracker.use_occlusion_prediction
            print(
                f"Occlusion prediction: {'✓ ON' if tracker.use_occlusion_prediction else '✗ OFF'}"
            )
        elif key == ord("m"):
            current_idx = similarity_modes.index(tracker.similarity_mode)
            tracker.similarity_mode = similarity_modes[
                (current_idx + 1) % len(similarity_modes)
            ]
            print(f"Similarity mode: {tracker.similarity_mode.upper()}")

    # Cleanup
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    print(f"\n✓ Processed {frame_count} frames")
    print("✓ Tracking session ended")


if __name__ == "__main__":
    main()
