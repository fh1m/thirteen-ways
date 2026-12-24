"""Temporal memory for long-term object re-identification"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import deque
import time


class ObjectMemory:
    """Memory entry for a tracked object"""
    
    def __init__(
        self,
        track_id: int,
        features: np.ndarray,
        bbox: np.ndarray,
        timestamp: float,
        class_id: int = 0,
    ):
        """
        Initialize object memory
        
        Args:
            track_id: Track ID
            features: Appearance features (e.g., DINOv2)
            bbox: Bounding box
            timestamp: Timestamp
            class_id: Class ID
        """
        self.track_id = track_id
        self.features = features.copy()
        self.bbox = bbox.copy()
        self.timestamp = timestamp
        self.class_id = class_id
        self.last_seen = timestamp
        self.occurrence_count = 1
        self.trajectory = deque([bbox], maxlen=50)  # Store trajectory
    
    def update(self, features: np.ndarray, bbox: np.ndarray, timestamp: float):
        """Update memory with new observation"""
        # Update features (exponential moving average)
        alpha = 0.7
        self.features = alpha * self.features + (1 - alpha) * features
        
        # Update bbox
        self.bbox = bbox.copy()
        self.timestamp = timestamp
        self.last_seen = timestamp
        self.occurrence_count += 1
        self.trajectory.append(bbox)
    
    def similarity(self, features: np.ndarray) -> float:
        """Calculate similarity to given features"""
        # Cosine similarity
        feat_norm = self.features / (np.linalg.norm(self.features) + 1e-8)
        query_norm = features / (np.linalg.norm(features) + 1e-8)
        return np.dot(feat_norm, query_norm)
    
    def age(self, current_time: float) -> float:
        """Get age since last seen"""
        return current_time - self.last_seen


class TemporalMemory:
    """Long-term memory for object re-identification"""
    
    def __init__(
        self,
        similarity_threshold: float = 0.7,
        max_age_seconds: float = 30.0,
        max_memory_size: int = 1000,
    ):
        """
        Initialize temporal memory
        
        Args:
            similarity_threshold: Minimum similarity for re-identification
            max_age_seconds: Maximum age before forgetting
            max_memory_size: Maximum number of objects to remember
        """
        self.similarity_threshold = similarity_threshold
        self.max_age_seconds = max_age_seconds
        self.max_memory_size = max_memory_size
        
        # Memory storage: track_id -> ObjectMemory
        self.memory: Dict[int, ObjectMemory] = {}
        
        # Track ID mapping: old_id -> new_id (for re-identification)
        self.id_mapping: Dict[int, int] = {}
    
    def add(
        self,
        track_id: int,
        features: np.ndarray,
        bbox: np.ndarray,
        class_id: int = 0,
    ) -> int:
        """
        Add or update object in memory
        
        Args:
            track_id: Current track ID
            features: Appearance features
            bbox: Bounding box
            class_id: Class ID
        
        Returns:
            Final track ID (may be re-identified)
        """
        timestamp = time.time()
        
        # Try to re-identify
        reidentified_id = self._reidentify(features, bbox, class_id, timestamp)
        
        if reidentified_id is not None:
            # Re-identified: update existing memory
            self.memory[reidentified_id].update(features, bbox, timestamp)
            self.id_mapping[track_id] = reidentified_id
            return reidentified_id
        else:
            # New object: add to memory
            if track_id not in self.memory:
                # Check memory size
                if len(self.memory) >= self.max_memory_size:
                    self._forget_oldest()
                
                self.memory[track_id] = ObjectMemory(
                    track_id, features, bbox, timestamp, class_id
                )
            else:
                self.memory[track_id].update(features, bbox, timestamp)
            
            return track_id
    
    def _reidentify(
        self,
        features: np.ndarray,
        bbox: np.ndarray,
        class_id: int,
        timestamp: float
    ) -> Optional[int]:
        """Try to re-identify object from memory"""
        best_match_id = None
        best_similarity = self.similarity_threshold
        
        for mem_id, memory in self.memory.items():
            # Check age
            if memory.age(timestamp) > self.max_age_seconds:
                continue
            
            # Check class match
            if memory.class_id != class_id:
                continue
            
            # Calculate similarity
            similarity = memory.similarity(features)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match_id = mem_id
        
        return best_match_id
    
    def _forget_oldest(self):
        """Remove oldest memory entry"""
        if len(self.memory) == 0:
            return
        
        current_time = time.time()
        oldest_id = None
        oldest_age = -1
        
        for mem_id, memory in self.memory.items():
            age = memory.age(current_time)
            if age > oldest_age:
                oldest_age = age
                oldest_id = mem_id
        
        if oldest_id is not None:
            del self.memory[oldest_id]
    
    def cleanup(self):
        """Remove old memories"""
        current_time = time.time()
        to_remove = []
        
        for mem_id, memory in self.memory.items():
            if memory.age(current_time) > self.max_age_seconds:
                to_remove.append(mem_id)
        
        for mem_id in to_remove:
            del self.memory[mem_id]
    
    def get_memory(self, track_id: int) -> Optional[ObjectMemory]:
        """Get memory for a track ID"""
        # Check if re-identified
        actual_id = self.id_mapping.get(track_id, track_id)
        return self.memory.get(actual_id)
    
    def get_trajectory(self, track_id: int) -> Optional[List[np.ndarray]]:
        """Get trajectory for a track"""
        memory = self.get_memory(track_id)
        if memory:
            return list(memory.trajectory)
        return None
    
    def reset(self):
        """Reset memory"""
        self.memory.clear()
        self.id_mapping.clear()

