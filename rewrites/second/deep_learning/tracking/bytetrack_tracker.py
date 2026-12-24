"""ByteTrack tracker implementation for fast multi-object tracking"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import deque
import time


class Track:
    """Track object for ByteTrack"""
    
    def __init__(self, bbox: np.ndarray, track_id: int, score: float, frame_id: int):
        """
        Initialize track
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
            track_id: Unique track ID
            score: Detection confidence score
            frame_id: Current frame ID
        """
        self.track_id = track_id
        self.bbox = bbox.copy()
        self.score = score
        self.frame_id = frame_id
        self.state = 'tracked'  # 'tracked', 'lost', 'removed'
        self.is_activated = False
        self.track_len = 0
        self.start_frame = frame_id
        
        # Kalman filter state (simplified - full KF can be added)
        self.mean = np.array([bbox[0], bbox[1], bbox[2], bbox[3]], dtype=np.float32)
        self.covariance = np.eye(4, dtype=np.float32) * 10.0
    
    def update(self, bbox: np.ndarray, score: float, frame_id: int):
        """Update track with new detection"""
        self.bbox = bbox.copy()
        self.score = score
        self.frame_id = frame_id
        self.track_len += 1
        self.is_activated = True
        self.state = 'tracked'
        
        # Update Kalman state (simplified)
        self.mean = 0.8 * self.mean + 0.2 * np.array([bbox[0], bbox[1], bbox[2], bbox[3]])
    
    def predict(self):
        """Predict next bbox position (simplified constant velocity)"""
        # Simple prediction - can be enhanced with proper Kalman filter
        return self.mean.copy()
    
    def mark_lost(self):
        """Mark track as lost"""
        self.state = 'lost'
    
    def mark_removed(self):
        """Mark track for removal"""
        self.state = 'removed'


class ByteTrackTracker:
    """ByteTrack: Multi-object tracking by associating every detection box"""
    
    def __init__(
        self,
        track_thresh: float = 0.5,
        high_thresh: float = 0.6,
        match_thresh: float = 0.8,
        frame_rate: int = 30,
        track_buffer: int = 30,
    ):
        """
        Initialize ByteTrack tracker
        
        Args:
            track_thresh: Detection confidence threshold
            high_thresh: High confidence threshold for first matching stage
            match_thresh: IoU threshold for matching
            frame_rate: Video frame rate
            track_buffer: Buffer for lost tracks
        """
        self.track_thresh = track_thresh
        self.high_thresh = high_thresh
        self.match_thresh = match_thresh
        self.frame_rate = frame_rate
        self.track_buffer = track_buffer
        
        self.tracked_tracks: List[Track] = []
        self.lost_tracks: List[Track] = []
        self.removed_tracks: List[Track] = []
        
        self.frame_id = 0
        self.next_id = 1
    
    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        Update tracker with new detections
        
        Args:
            detections: List of detections, each with keys:
                - 'bbox': [x1, y1, x2, y2]
                - 'score': confidence score
                - 'class': class ID (optional)
        
        Returns:
            List of tracked objects with 'track_id' added
        """
        self.frame_id += 1
        
        # Separate high and low confidence detections
        detections_high = [d for d in detections if d['score'] >= self.high_thresh]
        detections_low = [d for d in detections if self.track_thresh <= d['score'] < self.high_thresh]
        
        # Predict current tracks
        for track in self.tracked_tracks:
            track.predict()
        
        # First matching: high confidence detections with tracked tracks
        matches, unmatched_dets, unmatched_trks = self._associate(
            detections_high, self.tracked_tracks
        )
        
        # Update matched tracks
        for m in matches:
            det_idx, trk_idx = m
            self.tracked_tracks[trk_idx].update(
                detections_high[det_idx]['bbox'],
                detections_high[det_idx]['score'],
                self.frame_id
            )
        
        # Second matching: low confidence detections with lost tracks
        matches_low, unmatched_dets_low, unmatched_trks_low = self._associate(
            detections_low, self.lost_tracks
        )
        
        # Update matched lost tracks
        for m in matches_low:
            det_idx, trk_idx = m
            track = self.lost_tracks[trk_idx]
            track.update(
                detections_low[det_idx]['bbox'],
                detections_low[det_idx]['score'],
                self.frame_id
            )
            # Move back to tracked
            self.tracked_tracks.append(track)
            self.lost_tracks.remove(track)
        
        # Create new tracks from unmatched high confidence detections
        for det_idx in unmatched_dets:
            if detections_high[det_idx]['score'] >= self.high_thresh:
                self._init_track(detections_high[det_idx])
        
        # Mark unmatched tracks as lost
        for trk_idx in unmatched_trks:
            self.tracked_tracks[trk_idx].mark_lost()
            self.lost_tracks.append(self.tracked_tracks[trk_idx])
            self.tracked_tracks.remove(self.tracked_tracks[trk_idx])
        
        # Remove old lost tracks
        self.lost_tracks = [
            t for t in self.lost_tracks
            if self.frame_id - t.frame_id <= self.track_buffer
        ]
        
        # Prepare output
        output = []
        for track in self.tracked_tracks:
            if track.is_activated:
                output.append({
                    'bbox': track.bbox.tolist() if isinstance(track.bbox, np.ndarray) else track.bbox,
                    'track_id': track.track_id,
                    'score': track.score,
                    'class': getattr(track, 'class_id', 0),
                })
        
        return output
    
    def _associate(
        self,
        detections: List[Dict],
        tracks: List[Track]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Associate detections with tracks using IoU
        
        Returns:
            matches: List of (detection_idx, track_idx) pairs
            unmatched_dets: List of unmatched detection indices
            unmatched_trks: List of unmatched track indices
        """
        if len(detections) == 0 or len(tracks) == 0:
            return [], list(range(len(detections))), list(range(len(tracks)))
        
        # Calculate IoU matrix
        iou_matrix = np.zeros((len(detections), len(tracks)))
        for i, det in enumerate(detections):
            for j, track in enumerate(tracks):
                iou_matrix[i, j] = self._iou(det['bbox'], track.bbox)
        
        # Hungarian algorithm (simplified greedy matching)
        matches = []
        unmatched_dets = list(range(len(detections)))
        unmatched_trks = list(range(len(tracks)))
        
        # Greedy matching (can be replaced with scipy.optimize.linear_sum_assignment)
        while True:
            if len(unmatched_dets) == 0 or len(unmatched_trks) == 0:
                break
            
            # Find best match
            best_iou = -1
            best_det_idx = -1
            best_trk_idx = -1
            
            for det_idx in unmatched_dets:
                for trk_idx in unmatched_trks:
                    iou = iou_matrix[det_idx, trk_idx]
                    if iou > best_iou and iou >= self.match_thresh:
                        best_iou = iou
                        best_det_idx = det_idx
                        best_trk_idx = trk_idx
            
            if best_iou < 0:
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
    
    def _init_track(self, detection: Dict):
        """Initialize new track from detection"""
        bbox = np.array(detection['bbox'])
        track = Track(bbox, self.next_id, detection['score'], self.frame_id)
        track.class_id = detection.get('class', 0)
        self.tracked_tracks.append(track)
        self.next_id += 1
    
    def reset(self):
        """Reset tracker state"""
        self.tracked_tracks.clear()
        self.lost_tracks.clear()
        self.removed_tracks.clear()
        self.frame_id = 0
        self.next_id = 1

