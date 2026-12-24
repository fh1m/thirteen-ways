"""Hybrid tracker that adaptively selects between ByteTrack and DeepSORT"""

import numpy as np
from typing import List, Dict, Optional
from .bytetrack_tracker import ByteTrackTracker
from .deepsort_tracker import DeepSORTTracker


class HybridTracker:
    """Adaptive tracker that switches between ByteTrack and DeepSORT"""
    
    def __init__(
        self,
        use_bytetrack_by_default: bool = True,
        scene_complexity_threshold: float = 0.5,
    ):
        """
        Initialize hybrid tracker
        
        Args:
            use_bytetrack_by_default: Use ByteTrack by default (faster)
            scene_complexity_threshold: Threshold for switching to DeepSORT
        """
        self.bytetrack = ByteTrackTracker()
        self.deepsort = DeepSORTTracker()
        self.use_bytetrack_by_default = use_bytetrack_by_default
        self.scene_complexity_threshold = scene_complexity_threshold
        
        self.current_tracker = self.bytetrack if use_bytetrack_by_default else self.deepsort
        self.tracker_history = []  # Track which tracker was used
    
    def _analyze_scene_complexity(self, detections: List[Dict]) -> float:
        """
        Analyze scene complexity to decide which tracker to use
        
        Returns:
            Complexity score (0.0 = simple, 1.0 = complex)
        """
        if len(detections) == 0:
            return 0.0
        
        # Factors that increase complexity:
        # 1. Number of detections
        num_detections = len(detections)
        detection_factor = min(1.0, num_detections / 10.0)
        
        # 2. Average confidence (lower = more complex)
        avg_confidence = np.mean([d['score'] for d in detections])
        confidence_factor = 1.0 - avg_confidence
        
        # 3. Detection density (overlapping detections)
        density_factor = 0.0
        if len(detections) > 1:
            overlaps = 0
            for i, det1 in enumerate(detections):
                for det2 in detections[i+1:]:
                    iou = self._iou(det1['bbox'], det2['bbox'])
                    if iou > 0.3:
                        overlaps += 1
            max_overlaps = len(detections) * (len(detections) - 1) / 2
            density_factor = min(1.0, overlaps / max(max_overlaps, 1))
        
        # Weighted combination
        complexity = (
            0.3 * detection_factor +
            0.3 * confidence_factor +
            0.4 * density_factor
        )
        
        return complexity
    
    def _iou(self, bbox1, bbox2) -> float:
        """Calculate IoU between two bounding boxes"""
        bbox1 = np.array(bbox1)
        bbox2 = np.array(bbox2)
        
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        inter = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - inter
        
        return inter / union if union > 0 else 0.0
    
    def update(
        self,
        detections: List[Dict],
        features: Optional[List[np.ndarray]] = None
    ) -> List[Dict]:
        """
        Update tracker with new detections
        
        Args:
            detections: List of detections
            features: Optional appearance features for DeepSORT
        
        Returns:
            List of tracked objects
        """
        # Analyze scene complexity
        complexity = self._analyze_scene_complexity(detections)
        
        # Decide which tracker to use
        use_deepsort = complexity > self.scene_complexity_threshold
        
        if use_deepsort and self.current_tracker != self.deepsort:
            # Switch to DeepSORT
            self.current_tracker = self.deepsort
            self.tracker_history.append('deepsort')
        elif not use_deepsort and self.current_tracker != self.bytetrack:
            # Switch to ByteTrack
            self.current_tracker = self.bytetrack
            self.tracker_history.append('bytetrack')
        else:
            self.tracker_history.append('same')
        
        # Update current tracker
        if isinstance(self.current_tracker, DeepSORTTracker):
            return self.current_tracker.update(detections, features)
        else:
            return self.current_tracker.update(detections)
    
    def reset(self):
        """Reset both trackers"""
        self.bytetrack.reset()
        self.deepsort.reset()
        self.current_tracker = self.bytetrack if self.use_bytetrack_by_default else self.deepsort
        self.tracker_history.clear()
    
    def get_tracker_name(self) -> str:
        """Get name of current tracker"""
        if isinstance(self.current_tracker, DeepSORTTracker):
            return "DeepSORT"
        else:
            return "ByteTrack"

