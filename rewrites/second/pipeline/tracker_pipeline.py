"""Main tracker pipeline orchestrating all components"""

import cv2
import numpy as np
import time
import math
from collections import deque
from typing import Optional, Tuple, Dict

from deep_learning.object_detector import ObjectDetector
from deep_learning.depth_estimator import DepthEstimator
from deep_learning.feature_extractor import FastDINOv2FeatureExtractor
from pure_cv.pose_estimator import PoseEstimator
from control.pid_controller import PIDController
from ui.visualizations import TrackingVisualizer
from ui.panels import PanelRenderer
from utils.cuda_utils import CUDAAccelerator


class TrackerPipeline:
    """Main pipeline orchestrating tracking, control, and visualization"""
    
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
        imgsz=640,
    ):
        self.role = role
        self.conf_threshold = conf_threshold
        self.target_class = target_class
        self.use_dinov2 = use_dinov2
        self.feature_threshold = feature_threshold
        self.similarity_mode = similarity_mode
        self.use_depth = use_depth
        self.update_interval = update_interval
        self.depth_interval = depth_interval
        
        # Initialize CUDA accelerator
        self.cuda_accelerator = CUDAAccelerator()
        
        # Initialize deep learning components
        self.object_detector = ObjectDetector(
            model_path=model_path,
            conf_threshold=conf_threshold,
            imgsz=imgsz,
            tracker_type="hybrid",  # Use hybrid tracker by default
            use_temporal_memory=True,
        )
        
        self.depth_estimator = (
            DepthEstimator(model_type=depth_model) if use_depth else None
        )
        self.feature_extractor = (
            FastDINOv2FeatureExtractor() if use_dinov2 else None
        )
        
        # Connect feature extractor to object detector for DeepSORT
        if self.feature_extractor and self.object_detector.advanced_tracker:
            self.object_detector.set_feature_extractor(self.feature_extractor)
        
        # Initialize pure CV components
        self.pose_estimator = PoseEstimator(
            role=role,
            cuda_accelerator=self.cuda_accelerator
        )
        
        # Initialize control components
        self.pid_x = PIDController(kp=0.1, ki=0.01, kd=0.05)
        self.pid_y = PIDController(kp=0.1, ki=0.01, kd=0.05)
        self.pid_z = PIDController(kp=0.05, ki=0.005, kd=0.02)
        
        # Initialize UI components
        self.visualizer = TrackingVisualizer()
        self.panel_renderer = PanelRenderer()
        
        # State
        self.frame_count = 0
        self.image_center_x = None
        self.image_center_y = None
        self.current_track_id = None
        self.target_features = None
        self.target_position = None
        self.target_depth_history = deque(maxlen=20)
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
        
        # Depth map cache
        self.current_depth_map = None
    
    def setup_image_size(self, frame):
        """Setup image center coordinates"""
        h, w = frame.shape[:2]
        self.image_center_x = w // 2
        self.image_center_y = h // 2
    
    def should_update_features(self):
        """Check if features should be updated"""
        return self.frame_count % self.update_interval == 0
    
    def should_update_depth(self):
        """Check if depth should be updated"""
        return self.frame_count % self.depth_interval == 0
    
    def update_depth_map(self, frame):
        """Update depth map"""
        if not self.use_depth or not self.should_update_depth():
            return
        self.current_depth_map = self.depth_estimator.estimate_depth(
            frame, use_cache=True
        )
    
    def extract_crop(self, frame, box):
        """Extract crop from bounding box"""
        xyxy = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = map(int, xyxy)
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2]
    
    def update_target_features(self, frame, box):
        """Update target features"""
        if not self.use_dinov2 or not self.should_update_features():
            return
        crop = self.extract_crop(frame, box)
        if crop is not None:
            features = self.feature_extractor.extract_features(crop)
            if features is not None:
                self.target_features = features
    
    def get_target_depth(self, box):
        """Get target depth from depth map"""
        if not self.use_depth or self.current_depth_map is None:
            return None, None, None
        xyxy = box.xyxy.cpu().numpy()[0]
        mean_depth, median_depth, min_depth = self.depth_estimator.get_object_depth(
            self.current_depth_map, xyxy
        )
        if mean_depth is not None:
            self.target_depth_history.append(median_depth)
        return mean_depth, median_depth, min_depth
    
    def select_target(self, frame, results):
        """Select target from detection results"""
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
        """Estimate distance to target"""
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
        """Estimate velocity from position changes"""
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
        """Compute PID control signals"""
        if box is None:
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
        """Update FPS calculation"""
        current_time = time.time()
        fps = 1.0 / (current_time - self.last_time + 1e-6)
        self.fps_history.append(fps)
        self.last_time = current_time
        return fps
    
    def process_frame(self, frame):
        """Process a single frame through the pipeline"""
        self.frame_count += 1
        
        if self.image_center_x is None:
            self.setup_image_size(frame)
        
        # Update depth
        self.update_depth_map(frame)
        
        # Detect objects
        results = self.object_detector.detect(frame)
        target_box = self.select_target(frame, results)
        
        # Get depth if available
        if target_box and self.use_depth:
            self.get_target_depth(target_box)
        
        # Compute control signals
        control_x, control_y, control_z = self.compute_control_signals(target_box)
        
        # Estimate distance and velocity
        if target_box:
            distance_m = self.estimate_distance_meters(target_box)
            if distance_m:
                self.distance_history.append(distance_m)
            
            xyxy = target_box.xyxy.cpu().numpy()[0]
            center_x = int((xyxy[0] + xyxy[2]) / 2)
            center_y = int((xyxy[1] + xyxy[3]) / 2)
            vx, vy, speed = self.estimate_velocity((center_x, center_y))
            self.velocity_history.append(speed)
        
        # Process pure CV
        pose_data = self.pose_estimator.process_frame(frame, camera_hint=self.role)
        
        # Update FPS
        fps = self.update_fps()
        
        return {
            "target_box": target_box,
            "control_x": control_x,
            "control_y": control_y,
            "control_z": control_z,
            "pose_data": pose_data,
            "fps": fps,
        }
    
    def visualize_frame(self, frame, process_result):
        """Visualize frame with tracking and pure CV"""
        target_box = process_result["target_box"]
        control_x = process_result["control_x"]
        control_y = process_result["control_y"]
        control_z = process_result["control_z"]
        pose_data = process_result["pose_data"]
        fps = process_result["fps"]
        
        # DL View
        dl_view = self.visualizer.visualize_tracking(
            frame,
            target_box,
            control_x,
            control_y,
            control_z,
            (self.image_center_x, self.image_center_y),
            self.tracked_positions,
            self.lost_track_counter,
            depth_map=self.current_depth_map,
            depth_estimator=self.depth_estimator,
            model=self.object_detector.model,
            feature_similarities=self.feature_similarities,
            feature_threshold=self.feature_threshold,
            fps=fps,
        )
        
        # Pure CV View
        cv_view = self.visualizer.render_pure_cv_view(
            frame, pose_data, camera_hint=self.role
        )
        
        return dl_view, cv_view
    
    def get_panel_data(self):
        """Get data for panel rendering"""
        return {
            "control_history": self.control_history,
            "cv_pose_history": self.pose_estimator.cv_pose_history,
            "flow_speed_history": self.pose_estimator.flow_speed_history,
            "pid_controller": self.pid_x,
            "front_heading": self.pose_estimator.heading_front_deg,
            "front_conf": self.pose_estimator.heading_front_conf,
            "down_heading": (
                float(np.mean(list(self.pose_estimator.heading_history_down)[-5:]))
                if len(self.pose_estimator.heading_history_down) > 0
                else None
            ),
            "down_conf": (
                self.pose_estimator.confidence_history_down[-1]
                if len(self.pose_estimator.confidence_history_down) > 0
                else 0.0
            ),
            "heading_history_down": self.pose_estimator.heading_history_down,
        }
    
    def reset_tracking(self):
        """Reset tracking state"""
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

