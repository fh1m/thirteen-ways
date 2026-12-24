"""DeepSORT tracker implementation with Kalman filter and appearance features"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import deque
import time

try:
    from scipy.optimize import linear_sum_assignment
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("Warning: scipy not available. DeepSORT will use simplified matching.")


class KalmanFilter:
    """Simplified Kalman filter for motion prediction"""
    
    def __init__(self):
        """Initialize Kalman filter"""
        # State: [cx, cy, s, r, vx, vy, vs, vr]
        # cx, cy: center coordinates
        # s: scale (area)
        # r: aspect ratio
        # vx, vy, vs, vr: velocities
        self.ndim = 8
        self.dt = 1.0  # Time step
        
        # State transition matrix (constant velocity model)
        self.F = np.eye(self.ndim, dtype=np.float32)
        self.F[0, 4] = self.dt
        self.F[1, 5] = self.dt
        self.F[2, 6] = self.dt
        self.F[3, 7] = self.dt
        
        # Measurement matrix (we observe cx, cy, s, r)
        self.H = np.zeros((4, self.ndim), dtype=np.float32)
        self.H[0, 0] = 1  # cx
        self.H[1, 1] = 1  # cy
        self.H[2, 2] = 1  # s
        self.H[3, 3] = 1  # r
        
        # Process noise covariance
        self.Q = np.eye(self.ndim, dtype=np.float32) * 0.1
        
        # Measurement noise covariance
        self.R = np.eye(4, dtype=np.float32) * 1.0
    
    def init(self, bbox: np.ndarray):
        """
        Initialize filter with bounding box
        
        Args:
            bbox: [x1, y1, x2, y2]
        """
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        s = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])  # area
        r = (bbox[2] - bbox[0]) / (bbox[3] - bbox[1] + 1e-6)  # aspect ratio
        
        self.x = np.array([cx, cy, s, r, 0, 0, 0, 0], dtype=np.float32)
        self.P = np.eye(self.ndim, dtype=np.float32) * 10.0
    
    def predict(self):
        """Predict next state"""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
    
    def update(self, bbox: np.ndarray):
        """
        Update filter with new measurement
        
        Args:
            bbox: [x1, y1, x2, y2]
        """
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        s = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        r = (bbox[2] - bbox[0]) / (bbox[3] - bbox[1] + 1e-6)
        z = np.array([cx, cy, s, r], dtype=np.float32)
        
        # Innovation
        y = z - self.H @ self.x
        
        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R
        
        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # Update
        self.x = self.x + K @ y
        self.P = (np.eye(self.ndim) - K @ self.H) @ self.P
    
    def get_bbox(self) -> np.ndarray:
        """Get predicted bounding box"""
        cx, cy, s, r = self.x[0], self.x[1], self.x[2], self.x[3]
        w = np.sqrt(s * r)
        h = s / w
        
        return np.array([
            cx - w / 2,
            cy - h / 2,
            cx + w / 2,
            cy + h / 2
        ], dtype=np.float32)


class DeepSORTTrack:
    """Track object for DeepSORT"""
    
    def __init__(self, bbox: np.ndarray, track_id: int, score: float, features: np.ndarray, frame_id: int):
        """
        Initialize DeepSORT track
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
            track_id: Unique track ID
            score: Detection confidence score
            features: Appearance features vector
            frame_id: Current frame ID
        """
        self.track_id = track_id
        self.score = score
        self.frame_id = frame_id
        self.state = 'tentative'  # 'tentative', 'confirmed', 'deleted'
        self.time_since_update = 0
        self.hits = 1
        self.age = 1
        
        # Kalman filter
        self.kf = KalmanFilter()
        self.kf.init(bbox)
        
        # Appearance features
        self.features = deque([features], maxlen=100)
        self.smooth_feat = features.copy()
        self.alpha = 0.9  # Smoothing factor for features
    
    def update(self, bbox: np.ndarray, score: float, features: np.ndarray, frame_id: int):
        """Update track with new detection"""
        self.kf.update(bbox)
        self.score = score
        self.frame_id = frame_id
        self.time_since_update = 0
        self.hits += 1
        self.age += 1
        
        # Update appearance features
        self.features.append(features)
        self.smooth_feat = self.alpha * self.smooth_feat + (1 - self.alpha) * features
        
        if self.state == 'tentative' and self.hits >= 3:
            self.state = 'confirmed'
    
    def predict(self):
        """Predict next bbox position"""
        self.kf.predict()
        self.age += 1
        if self.state == 'tentative':
            self.time_since_update += 1
    
    def mark_missed(self):
        """Mark track as missed"""
        self.time_since_update += 1
    
    def is_confirmed(self) -> bool:
        """Check if track is confirmed"""
        return self.state == 'confirmed'
    
    def is_deleted(self) -> bool:
        """Check if track should be deleted"""
        return self.time_since_update > 30  # Max age without update


class DeepSORTTracker:
    """DeepSORT: Tracking with deep association metric"""
    
    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        max_iou_distance: float = 0.7,
        max_cosine_distance: float = 0.2,
        nn_budget: int = 100,
    ):
        """
        Initialize DeepSORT tracker
        
        Args:
            max_age: Maximum age of track without update
            min_hits: Minimum hits to confirm track
            iou_threshold: IoU threshold for matching
            max_iou_distance: Maximum IoU distance for matching
            max_cosine_distance: Maximum cosine distance for appearance matching
            nn_budget: Budget for appearance features
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.max_iou_distance = max_iou_distance
        self.max_cosine_distance = max_cosine_distance
        self.nn_budget = nn_budget
        
        self.tracks: List[DeepSORTTrack] = []
        self.frame_id = 0
        self.next_id = 1
    
    def update(
        self,
        detections: List[Dict],
        features: Optional[List[np.ndarray]] = None
    ) -> List[Dict]:
        """
        Update tracker with new detections
        
        Args:
            detections: List of detections with 'bbox' and 'score'
            features: Optional list of appearance feature vectors
        
        Returns:
            List of tracked objects with 'track_id' added
        """
        self.frame_id += 1
        
        # Generate features if not provided (use simple features)
        if features is None:
            features = [self._generate_simple_features(d['bbox']) for d in detections]
        
        # Predict all tracks
        for track in self.tracks:
            track.predict()
        
        # Separate confirmed and unconfirmed tracks
        confirmed_tracks = [t for t in self.tracks if t.is_confirmed()]
        unconfirmed_tracks = [t for t in self.tracks if not t.is_confirmed()]
        
        # Match confirmed tracks
        matches_a, unmatched_tracks_a, unmatched_dets_a = self._associate(
            detections, features, confirmed_tracks
        )
        
        # Update matched tracks
        for det_idx, trk_idx in matches_a:
            self.tracks[trk_idx].update(
                detections[det_idx]['bbox'],
                detections[det_idx]['score'],
                features[det_idx],
                self.frame_id
            )
        
        # Match unconfirmed tracks with remaining detections
        detections_remaining = [detections[i] for i in unmatched_dets_a]
        features_remaining = [features[i] for i in unmatched_dets_a]
        
        matches_b, unmatched_tracks_b, unmatched_dets_b = self._associate(
            detections_remaining, features_remaining, unconfirmed_tracks
        )
        
        # Update matched unconfirmed tracks
        for det_idx, trk_idx in matches_b:
            actual_det_idx = unmatched_dets_a[det_idx]
            self.tracks[trk_idx].update(
                detections[actual_det_idx]['bbox'],
                detections[actual_det_idx]['score'],
                features[actual_det_idx],
                self.frame_id
            )
        
        # Create new tracks from unmatched detections
        for det_idx in unmatched_dets_b:
            actual_det_idx = unmatched_dets_a[det_idx]
            self._init_track(
                detections[actual_det_idx],
                features[actual_det_idx]
            )
        
        # Mark unmatched tracks as missed
        unmatched_all = unmatched_tracks_a + unmatched_tracks_b
        for trk_idx in unmatched_all:
            self.tracks[trk_idx].mark_missed()
        
        # Remove deleted tracks
        self.tracks = [t for t in self.tracks if not t.is_deleted()]
        
        # Prepare output
        output = []
        for track in self.tracks:
            if track.is_confirmed():
                bbox = track.kf.get_bbox()
                output.append({
                    'bbox': bbox.tolist(),
                    'track_id': track.track_id,
                    'score': track.score,
                    'class': getattr(track, 'class_id', 0),
                })
        
        return output
    
    def _associate(
        self,
        detections: List[Dict],
        features: List[np.ndarray],
        tracks: List[DeepSORTTrack]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Associate detections with tracks using IoU and appearance"""
        if len(detections) == 0 or len(tracks) == 0:
            return [], list(range(len(detections))), list(range(len(tracks)))
        
        # Calculate cost matrix
        cost_matrix = np.zeros((len(detections), len(tracks)))
        
        for i, det in enumerate(detections):
            for j, track in enumerate(tracks):
                # IoU distance
                iou = self._iou(det['bbox'], track.kf.get_bbox())
                iou_dist = 1.0 - iou
                
                # Cosine distance (appearance)
                feat_dist = self._cosine_distance(features[i], track.smooth_feat)
                
                # Combined cost (weighted)
                cost_matrix[i, j] = 0.5 * iou_dist + 0.5 * feat_dist
        
        # Hungarian algorithm
        if SCIPY_AVAILABLE:
            row_indices, col_indices = linear_sum_assignment(cost_matrix)
            matches = []
            unmatched_dets = list(range(len(detections)))
            unmatched_trks = list(range(len(tracks)))
            
            for i, j in zip(row_indices, col_indices):
                if cost_matrix[i, j] < self.max_iou_distance:
                    matches.append((i, j))
                    if i in unmatched_dets:
                        unmatched_dets.remove(i)
                    if j in unmatched_trks:
                        unmatched_trks.remove(j)
            
            return matches, unmatched_dets, unmatched_trks
        else:
            # Simplified greedy matching
            return self._greedy_match(cost_matrix)
    
    def _greedy_match(self, cost_matrix: np.ndarray) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Greedy matching fallback"""
        matches = []
        unmatched_dets = list(range(cost_matrix.shape[0]))
        unmatched_trks = list(range(cost_matrix.shape[1]))
        
        while True:
            if len(unmatched_dets) == 0 or len(unmatched_trks) == 0:
                break
            
            min_cost = float('inf')
            best_det_idx = -1
            best_trk_idx = -1
            
            for det_idx in unmatched_dets:
                for trk_idx in unmatched_trks:
                    cost = cost_matrix[det_idx, trk_idx]
                    if cost < min_cost and cost < self.max_iou_distance:
                        min_cost = cost
                        best_det_idx = det_idx
                        best_trk_idx = trk_idx
            
            if best_det_idx < 0:
                break
            
            matches.append((best_det_idx, best_trk_idx))
            unmatched_dets.remove(best_det_idx)
            unmatched_trks.remove(best_trk_idx)
        
        return matches, unmatched_dets, unmatched_trks
    
    def _iou(self, bbox1: np.ndarray, bbox2: np.ndarray) -> float:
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
    
    def _cosine_distance(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        """Calculate cosine distance between feature vectors"""
        feat1_norm = feat1 / (np.linalg.norm(feat1) + 1e-8)
        feat2_norm = feat2 / (np.linalg.norm(feat2) + 1e-8)
        return 1.0 - np.dot(feat1_norm, feat2_norm)
    
    def _generate_simple_features(self, bbox: np.ndarray) -> np.ndarray:
        """Generate simple features from bbox (placeholder for real feature extractor)"""
        # Normalized bbox features
        bbox_norm = np.array(bbox, dtype=np.float32)
        # Add some simple features (can be replaced with DINOv2 features)
        features = np.concatenate([
            bbox_norm / 1000.0,  # Normalized coordinates
            [(bbox[2] - bbox[0]) / 100.0],  # Width
            [(bbox[3] - bbox[1]) / 100.0],  # Height
        ])
        return features / (np.linalg.norm(features) + 1e-8)
    
    def _init_track(self, detection: Dict, features: np.ndarray):
        """Initialize new track from detection"""
        bbox = np.array(detection['bbox'])
        track = DeepSORTTrack(
            bbox,
            self.next_id,
            detection['score'],
            features,
            self.frame_id
        )
        track.class_id = detection.get('class', 0)
        self.tracks.append(track)
        self.next_id += 1
    
    def reset(self):
        """Reset tracker state"""
        self.tracks.clear()
        self.frame_id = 0
        self.next_id = 1

