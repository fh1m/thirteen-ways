"""LSTM-based temporal tracking for object trajectory prediction"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple
from collections import deque


class LSTMTrajectoryModel(nn.Module):
    """LSTM model for trajectory prediction"""
    
    def __init__(
        self,
        input_size: int = 6,  # [x, y, w, h, vx, vy] or features
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        """
        Initialize LSTM trajectory model
        
        Args:
            input_size: Input feature size
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Linear(hidden_size, input_size)  # Predict next state
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input sequence [batch, seq_len, input_size]
        
        Returns:
            Predicted next state [batch, input_size]
        """
        lstm_out, _ = self.lstm(x)
        # Use last output
        last_output = lstm_out[:, -1, :]
        prediction = self.fc(last_output)
        return prediction


class LSTMTracker:
    """LSTM-based tracker for temporal continuity"""
    
    def __init__(
        self,
        sequence_length: int = 10,
        input_size: int = 6,
        hidden_size: int = 64,
        use_gpu: bool = True,
    ):
        """
        Initialize LSTM tracker
        
        Args:
            sequence_length: Length of trajectory sequence
            input_size: Input feature size (6 for bbox+velocity, or feature dim)
            hidden_size: LSTM hidden size
            use_gpu: Use GPU if available
        """
        self.sequence_length = sequence_length
        self.input_size = input_size
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.device = torch.device('cuda' if self.use_gpu else 'cpu')
        
        # Initialize model
        self.model = LSTMTrajectoryModel(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2
        ).to(self.device)
        
        self.model.eval()
        
        # Trajectory storage: track_id -> deque of states
        self.trajectories: Dict[int, deque] = {}
        self.next_id = 1
    
    def update(
        self,
        detections: List[Dict],
        track_ids: Optional[List[int]] = None
    ) -> Tuple[List[Dict], Dict[int, np.ndarray]]:
        """
        Update tracker with new detections
        
        Args:
            detections: List of detections with 'bbox'
            track_ids: Optional list of track IDs (if already tracked)
        
        Returns:
            Updated detections with predictions, and predictions dict
        """
        predictions = {}
        
        # Update trajectories
        for i, det in enumerate(detections):
            track_id = track_ids[i] if track_ids and i < len(track_ids) else None
            
            if track_id is None:
                # New track
                track_id = self.next_id
                self.next_id += 1
                self.trajectories[track_id] = deque(maxlen=self.sequence_length)
            
            # Extract state from bbox
            bbox = np.array(det['bbox'])
            state = self._bbox_to_state(bbox)
            
            # Add to trajectory
            if track_id not in self.trajectories:
                self.trajectories[track_id] = deque(maxlen=self.sequence_length)
            self.trajectories[track_id].append(state)
            
            # Predict next state if we have enough history
            if len(self.trajectories[track_id]) >= 3:
                pred_state = self._predict_next_state(track_id)
                pred_bbox = self._state_to_bbox(pred_state)
                predictions[track_id] = pred_bbox
                
                # Add prediction to detection
                det['predicted_bbox'] = pred_bbox.tolist()
                det['track_id'] = track_id
        
        # Clean up old tracks
        active_track_ids = set(track_ids) if track_ids else set()
        tracks_to_remove = [tid for tid in self.trajectories.keys() if tid not in active_track_ids]
        for tid in tracks_to_remove:
            if len(self.trajectories[tid]) == 0:
                del self.trajectories[tid]
        
        return detections, predictions
    
    def _bbox_to_state(self, bbox: np.ndarray) -> np.ndarray:
        """Convert bbox to state vector"""
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        
        # Calculate velocity if we have previous state
        vx, vy = 0.0, 0.0
        # (Velocity calculation would need previous state - simplified here)
        
        return np.array([cx, cy, w, h, vx, vy], dtype=np.float32)
    
    def _state_to_bbox(self, state: np.ndarray) -> np.ndarray:
        """Convert state vector to bbox"""
        cx, cy, w, h = state[0], state[1], state[2], state[3]
        return np.array([
            cx - w / 2,
            cy - h / 2,
            cx + w / 2,
            cy + h / 2
        ], dtype=np.float32)
    
    def _predict_next_state(self, track_id: int) -> np.ndarray:
        """Predict next state using LSTM"""
        trajectory = list(self.trajectories[track_id])
        
        if len(trajectory) < 2:
            # Not enough history, return last state
            return trajectory[-1]
        
        # Prepare input sequence
        seq = np.array(trajectory[-self.sequence_length:], dtype=np.float32)
        seq = seq.reshape(1, len(seq), self.input_size)  # [batch, seq_len, features]
        
        # Convert to tensor
        x = torch.from_numpy(seq).to(self.device)
        
        # Predict
        with torch.no_grad():
            pred = self.model(x)
            pred_state = pred.cpu().numpy()[0]
        
        return pred_state
    
    def get_trajectory(self, track_id: int) -> Optional[List[np.ndarray]]:
        """Get trajectory history for a track"""
        if track_id in self.trajectories:
            return list(self.trajectories[track_id])
        return None
    
    def reset(self):
        """Reset tracker"""
        self.trajectories.clear()
        self.next_id = 1

