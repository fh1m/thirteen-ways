import cv2
import numpy as np
import torch
import torch.nn.functional as F
import argparse
import math
import time
from collections import deque
from ultralytics import YOLO
from typing import Optional, Tuple, Dict


class DINOv2FeatureExtractor:
    """
    DINOv2 feature extractor for robust object representation
    """

    def __init__(
        self,
        model_name="dinov2_vits14",
        device="cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.device = device
        print(f"Loading DINOv2 model: {model_name} on {device}")

        # Load DINOv2 model from torch hub
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.model.to(self.device)
        self.model.eval()

        # Get patch size and feature dimension
        self.patch_size = self.model.patch_size
        self.embed_dim = self.model.embed_dim

        print(
            f"DINOv2 loaded: patch_size={self.patch_size}, embed_dim={self.embed_dim}"
        )

    def preprocess(self, image_crop):
        """Preprocess image crop for DINOv2"""
        # Resize to multiple of patch size (e.g., 224x224 for ViT-S/14)
        size = 224
        img_resized = cv2.resize(image_crop, (size, size))

        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

        # Normalize (ImageNet stats)
        img_normalized = img_rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_normalized = (img_normalized - mean) / std

        # Convert to tensor [1, 3, H, W] with float32 dtype
        img_tensor = (
            torch.from_numpy(img_normalized).permute(2, 0, 1).unsqueeze(0).float()
        )
        return img_tensor.to(self.device)

    def extract_features(self, image_crop):
        """Extract DINOv2 features from image crop"""
        if image_crop is None or image_crop.size == 0:
            return None

        with torch.no_grad():
            img_tensor = self.preprocess(image_crop)

            # Get CLS token (global feature) and patch tokens (dense features)
            features = self.model.forward_features(img_tensor)
            cls_token = features["x_norm_clstoken"]  # [1, embed_dim]
            patch_tokens = features["x_norm_patchtokens"]  # [1, num_patches, embed_dim]

            return {
                "cls_token": cls_token.cpu().numpy(),
                "patch_tokens": patch_tokens.cpu().numpy(),
                "img_tensor": img_tensor.cpu(),
            }

    def compute_similarity(self, features1, features2):
        """Compute cosine similarity between two feature sets"""
        if features1 is None or features2 is None:
            return 0.0

        # Use CLS tokens for global similarity
        cls1 = features1["cls_token"].flatten()
        cls2 = features2["cls_token"].flatten()

        # Cosine similarity
        similarity = np.dot(cls1, cls2) / (np.linalg.norm(cls1) * np.linalg.norm(cls2))
        return float(similarity)

    def compute_dense_similarity(self, features1, features2):
        """Compute dense patch-level similarity"""
        if features1 is None or features2 is None:
            return 0.0, None

        patches1 = features1["patch_tokens"][0]  # [num_patches, embed_dim]
        patches2 = features2["patch_tokens"][0]  # [num_patches, embed_dim]

        # Normalize patches
        patches1_norm = patches1 / (
            np.linalg.norm(patches1, axis=1, keepdims=True) + 1e-8
        )
        patches2_norm = patches2 / (
            np.linalg.norm(patches2, axis=1, keepdims=True) + 1e-8
        )

        # Compute similarity matrix [num_patches1, num_patches2]
        similarity_matrix = np.dot(patches1_norm, patches2_norm.T)

        # Average similarity
        avg_similarity = float(np.mean(similarity_matrix))

        return avg_similarity, similarity_matrix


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


class EnhancedObjectTracker:
    """
    Enhanced object tracking using YOLOv11 + DINOv2 with PID control
    """

    def __init__(
        self,
        model_path="yolo11n.pt",
        conf_threshold=0.7,
        use_dinov2=True,
        feature_threshold=0.7,
        target_class=None,
    ):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.target_class = target_class

        # Initialize DINOv2
        self.use_dinov2 = use_dinov2
        self.feature_extractor = DINOv2FeatureExtractor() if use_dinov2 else None
        self.feature_threshold = feature_threshold

        # Target tracking
        self.image_center_x = None
        self.image_center_y = None
        self.current_track_id = None
        self.target_features = None  # DINOv2 features of target
        self.feature_history = deque(maxlen=10)  # Store recent features for robustness

        # PID controllers
        self.pid_x = PIDController(kp=0.1, ki=0.01, kd=0.05)
        self.pid_y = PIDController(kp=0.1, ki=0.01, kd=0.05)
        self.pid_z = PIDController(kp=0.05, ki=0.005, kd=0.02)

        # Tracking history
        self.tracked_positions = deque(maxlen=60)
        self.lost_track_counter = 0
        self.max_lost_frames = 30  # Max frames before giving up on target

        # Performance metrics
        self.feature_similarities = deque(maxlen=100)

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
        """Extract image crop from bounding box"""
        xyxy = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = map(int, xyxy)

        # Ensure coordinates are within frame
        h, w = frame.shape[:2]
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]
        return crop

    def update_target_features(self, frame, box):
        """Update target features using DINOv2"""
        if not self.use_dinov2 or self.feature_extractor is None:
            return

        crop = self.extract_crop(frame, box)
        if crop is not None:
            features = self.feature_extractor.extract_features(crop)
            if features is not None:
                self.target_features = features
                self.feature_history.append(features)

    def select_target_with_features(self, frame, results):
        """
        Select target using both YOLO confidence and DINOv2 feature similarity
        """
        # If tracking active, try to find same ID
        if self.current_track_id is not None and results.boxes.id is not None:
            track_ids = results.boxes.id.int().cpu().tolist()
            if self.current_track_id in track_ids:
                idx = track_ids.index(self.current_track_id)
                box = results.boxes[idx]

                # Verify with features if available
                if self.use_dinov2 and self.target_features is not None:
                    crop = self.extract_crop(frame, box)
                    if crop is not None:
                        current_features = self.feature_extractor.extract_features(crop)
                        similarity = self.feature_extractor.compute_similarity(
                            self.target_features, current_features
                        )
                        self.feature_similarities.append(similarity)

                        # If similarity too low, consider re-identification
                        if similarity < self.feature_threshold:
                            print(
                                f"Warning: Feature similarity low ({similarity:.3f}), searching for better match..."
                            )
                            return self._reidentify_target(frame, results)

                self.lost_track_counter = 0
                return box

        # No active tracking or lost track - find best match
        if self.use_dinov2 and self.target_features is not None:
            return self._reidentify_target(frame, results)
        else:
            return self._select_by_confidence(results)

    def _select_by_confidence(self, results):
        """Select target by confidence only (fallback)"""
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
        """
        Re-identify target using DINOv2 feature matching
        """
        if len(results.boxes) == 0:
            return None

        best_box = None
        best_score = -1

        for box in results.boxes:
            # Check class filter
            if self.target_class is not None:
                cls = int(box.cls.item())
                if cls != self.target_class:
                    continue

            # Extract features
            crop = self.extract_crop(frame, box)
            if crop is not None:
                current_features = self.feature_extractor.extract_features(crop)

                # Compute similarity with target
                similarity = self.feature_extractor.compute_similarity(
                    self.target_features, current_features
                )

                # Combine with YOLO confidence
                conf = float(box.conf.item())
                combined_score = 0.6 * similarity + 0.4 * conf

                if combined_score > best_score:
                    best_score = combined_score
                    best_box = box

        if best_box is not None and best_score > 0.5:
            # Update tracking ID
            if results.boxes.id is not None:
                self.current_track_id = int(best_box.id.item())

            # Update features
            self.update_target_features(frame, best_box)
            self.lost_track_counter = 0

            print(f"Re-identified target with score: {best_score:.3f}")
            return best_box

        return None

    def select_target(self, frame, results):
        """Main target selection logic"""
        if self.use_dinov2:
            box = self.select_target_with_features(frame, results)
        else:
            box = self._select_by_confidence(results)

        if box is None:
            self.lost_track_counter += 1
        else:
            self.lost_track_counter = 0

            # Initialize target features on first detection
            if self.use_dinov2 and self.target_features is None:
                self.update_target_features(frame, box)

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
        if box is None:
            result = frame.copy()
            # Show lost tracking warning
            if self.lost_track_counter > 0:
                cv2.putText(
                    result,
                    f"LOST TRACK ({self.lost_track_counter} frames)",
                    (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )
            return result

        result = frame.copy()

        # Draw bounding box
        xyxy = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = map(int, xyxy)

        # Color based on feature similarity
        box_color = (0, 255, 0)  # Green by default
        if self.use_dinov2 and len(self.feature_similarities) > 0:
            recent_sim = self.feature_similarities[-1]
            if recent_sim < self.feature_threshold:
                box_color = (0, 165, 255)  # Orange for low similarity

        cv2.rectangle(result, (x1, y1), (x2, y2), box_color, 2)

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
            0.7,
            (255, 0, 0),
            2,
        )
        y_offset += 30
        cv2.putText(
            result,
            f"Control Y: {control_y:.2f}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        y_offset += 30
        cv2.putText(
            result,
            f"Control Z: {control_z:.2f}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )
        y_offset += 30

        # Display feature similarity if available
        if self.use_dinov2 and len(self.feature_similarities) > 0:
            recent_sim = self.feature_similarities[-1]
            avg_sim = np.mean(list(self.feature_similarities))
            cv2.putText(
                result,
                f"Feature Sim: {recent_sim:.3f} (avg: {avg_sim:.3f})",
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
            )
            y_offset += 30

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

    def reset_tracking(self):
        self.tracked_positions.clear()
        self.current_track_id = None
        self.target_features = None
        self.feature_history.clear()
        self.feature_similarities.clear()
        self.lost_track_counter = 0
        self.pid_x.reset()
        self.pid_y.reset()
        self.pid_z.reset()
        print("Tracking reset - select new target")


def main():
    parser = argparse.ArgumentParser(description="Enhanced PID tracking with DINOv2")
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
    parser.add_argument("--kp", type=float, default=0.1, help="Proportional gain")
    parser.add_argument("--ki", type=float, default=0.01, help="Integral gain")
    parser.add_argument("--kd", type=float, default=0.05, help="Derivative gain")
    parser.add_argument("--output", type=str, default=None, help="Output video path")
    args = parser.parse_args()

    # Initialize tracker
    tracker = EnhancedObjectTracker(
        model_path=args.model,
        conf_threshold=args.conf,
        use_dinov2=args.use_dinov2,
        feature_threshold=args.feature_threshold,
        target_class=args.class_id,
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

    print("Enhanced tracking started. Press 'q' to quit, 'r' to reset")
    print(f"DINOv2: {'ENABLED' if args.use_dinov2 else 'DISABLED'}")
    print(f"PID: Kp={args.kp}, Ki={args.ki}, Kd={args.kd}")

    # Main loop
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = tracker.detect_objects(frame)
        target_box = tracker.select_target(frame, results)

        if target_box is not None:
            control_x, control_y, control_z = tracker.compute_control_signals(
                target_box
            )
        else:
            control_x, control_y, control_z = 0, 0, 0

        viz = tracker.visualize_tracking(
            frame, target_box, control_x, control_y, control_z
        )

        cv2.imshow("Enhanced PID Tracking with DINOv2", viz)

        if writer is not None:
            writer.write(viz)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            tracker.reset_tracking()

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
