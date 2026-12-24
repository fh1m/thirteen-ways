"""YOLO-based object detection with advanced tracking support"""

import torch
import numpy as np
from ultralytics import YOLO
from typing import Optional, List, Dict
from .tracking.hybrid_tracker import HybridTracker
from .tracking.bytetrack_tracker import ByteTrackTracker
from .tracking.deepsort_tracker import DeepSORTTracker
from .temporal.temporal_memory import TemporalMemory


class ObjectDetector:
    """YOLO-based object detector with advanced tracking"""
    
    def __init__(
        self,
        model_path="yolo11n.pt",
        conf_threshold=0.7,
        imgsz=640,
        device=None,
        tracker_type: str = "hybrid",  # "yolo", "bytetrack", "deepsort", "hybrid"
        use_temporal_memory: bool = True,
    ):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.yolo_imgsz = imgsz
        self.tracker_type = tracker_type
        self.use_temporal_memory = use_temporal_memory
        
        # YOLO runtime preferences and safe fallbacks
        if device is None:
            self.yolo_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.yolo_device = device
        
        self.yolo_fp16 = True if torch.cuda.is_available() and self.yolo_device != "cpu" else False
        
        # Initialize advanced trackers
        self.advanced_tracker = None
        self.temporal_memory = TemporalMemory() if use_temporal_memory else None
        
        if tracker_type == "bytetrack":
            self.advanced_tracker = ByteTrackTracker()
        elif tracker_type == "deepsort":
            self.advanced_tracker = DeepSORTTracker()
        elif tracker_type == "hybrid":
            self.advanced_tracker = HybridTracker()
        # "yolo" uses built-in YOLO tracking
    
    def detect(self, frame, use_advanced_tracking: bool = True):
        """
        Detect objects in frame
        
        Args:
            frame: Input frame
            use_advanced_tracking: Use advanced tracker if available
        
        Returns:
            Detection results (YOLO format with enhanced tracking)
        """
        try:
            if self.tracker_type == "yolo" or not use_advanced_tracking:
                # Use YOLO built-in tracking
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
            else:
                # Use advanced tracking: detect first, then track
                results = self.model.predict(
                    frame,
                    verbose=False,
                    conf=self.conf_threshold,
                    device=self.yolo_device,
                    half=self.yolo_fp16,
                    imgsz=self.yolo_imgsz,
                )
                result = results[0]
                
                # Convert to detection format for advanced tracker
                detections = self._yolo_to_detections(result)
                
                # Extract features if using DeepSORT
                features = None
                if self.tracker_type in ["deepsort", "hybrid"]:
                    features = self._extract_detection_features(frame, detections)
                
                # Update advanced tracker
                tracked = self.advanced_tracker.update(detections, features)
                
                # Update temporal memory
                if self.temporal_memory:
                    for det in tracked:
                        track_id = det.get('track_id')
                        if track_id and 'features' in det:
                            self.temporal_memory.add(
                                track_id,
                                det['features'],
                                np.array(det['bbox']),
                                det.get('class', 0)
                            )
                
                # Convert back to YOLO format
                return self._tracked_to_yolo_format(result, tracked)
                
        except RuntimeError as e:
            msg = str(e)
            # Handle CUDA alloc/fuse failures gracefully by falling back
            if "CUBLAS_STATUS_ALLOC_FAILED" in msg or "CUDA out of memory" in msg:
                print("⚠ YOLO CUDA allocation failed. Falling back to CPU and disabling fusion/FP16.")
                self.yolo_device = "cpu"
                self.yolo_fp16 = False
                # Retry on CPU
                return self.detect(frame, use_advanced_tracking)
            raise
    
    def _yolo_to_detections(self, yolo_result) -> List[Dict]:
        """Convert YOLO results to detection format"""
        detections = []
        if yolo_result.boxes is not None:
            for box in yolo_result.boxes:
                xyxy = box.xyxy.cpu().numpy()[0]
                detections.append({
                    'bbox': xyxy.tolist(),
                    'score': float(box.conf.item()),
                    'class': int(box.cls.item()),
                })
        return detections
    
    def _extract_detection_features(self, frame, detections: List[Dict]) -> List[np.ndarray]:
        """Extract features for detections using feature extractor if available"""
        features = []
        
        if hasattr(self, 'feature_extractor') and self.feature_extractor is not None:
            # Use DINOv2 feature extractor
            import cv2
            for det in detections:
                bbox = np.array(det['bbox'], dtype=int)
                x1, y1, x2, y2 = bbox
                h, w = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                if x2 > x1 and y2 > y1:
                    crop = frame[y1:y2, x1:x2]
                    feat_dict = self.feature_extractor.extract_features(crop)
                    if feat_dict and 'cls_token' in feat_dict:
                        # Use CLS token as feature vector
                        feat = feat_dict['cls_token'].flatten()
                        features.append(feat)
                    else:
                        # Fallback to simple features
                        features.append(self._simple_features(det))
                else:
                    features.append(self._simple_features(det))
        else:
            # Fallback to simple features
            for det in detections:
                features.append(self._simple_features(det))
        
        return features
    
    def _simple_features(self, det: Dict) -> np.ndarray:
        """Generate simple features from detection"""
        bbox = np.array(det['bbox'])
        feat = np.array([
            bbox[0] / 1000.0,
            bbox[1] / 1000.0,
            (bbox[2] - bbox[0]) / 100.0,
            (bbox[3] - bbox[1]) / 100.0,
            det['score'],
            det['class'] / 100.0,
        ], dtype=np.float32)
        return feat / (np.linalg.norm(feat) + 1e-8)
    
    def _tracked_to_yolo_format(self, original_result, tracked: List[Dict]):
        """Convert tracked detections back to YOLO format"""
        # Create new boxes with track IDs
        # This is a simplified conversion - may need adjustment based on YOLO version
        if len(tracked) == 0:
            return original_result
        
        # Update boxes with track IDs
        # Note: This modifies the original result in place
        # A more robust implementation would create a new result object
        for i, track in enumerate(tracked):
            if i < len(original_result.boxes):
                # Update track ID if available
                if 'track_id' in track:
                    # YOLO boxes may have id attribute
                    if hasattr(original_result.boxes, 'id'):
                        # This is a simplified approach - actual implementation may differ
                        pass
        
        return original_result
    
    def get_class_name(self, class_id: int) -> str:
        """Get class name from class ID"""
        return self.model.names.get(class_id, "unknown")
    
    def set_feature_extractor(self, feature_extractor):
        """Set feature extractor for DeepSORT"""
        self.feature_extractor = feature_extractor

