"""Standard Kalman Filter for linear systems"""

import numpy as np
from typing import Optional


class StandardKalmanFilter:
    """Standard Kalman Filter for linear state estimation"""
    
    def __init__(
        self,
        state_dim: int,
        measurement_dim: int,
        process_noise: float = 0.1,
        measurement_noise: float = 0.1,
    ):
        """
        Initialize Kalman filter
        
        Args:
            state_dim: Dimension of state vector
            measurement_dim: Dimension of measurement vector
            process_noise: Process noise covariance (scalar or matrix)
            measurement_noise: Measurement noise covariance (scalar or matrix)
        """
        self.state_dim = state_dim
        self.measurement_dim = measurement_dim
        
        # State vector
        self.x = np.zeros(state_dim, dtype=np.float32)
        
        # Covariance matrix
        self.P = np.eye(state_dim, dtype=np.float32) * 1.0
        
        # State transition matrix (identity by default)
        self.F = np.eye(state_dim, dtype=np.float32)
        
        # Measurement matrix (identity by default)
        self.H = np.eye(measurement_dim, state_dim, dtype=np.float32)
        
        # Process noise covariance
        if isinstance(process_noise, (int, float)):
            self.Q = np.eye(state_dim, dtype=np.float32) * process_noise
        else:
            self.Q = np.array(process_noise, dtype=np.float32)
        
        # Measurement noise covariance
        if isinstance(measurement_noise, (int, float)):
            self.R = np.eye(measurement_dim, dtype=np.float32) * measurement_noise
        else:
            self.R = np.array(measurement_noise, dtype=np.float32)
    
    def predict(self):
        """Predict next state"""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
    
    def update(self, z: np.ndarray):
        """
        Update state with measurement
        
        Args:
            z: Measurement vector
        """
        z = np.array(z, dtype=np.float32).flatten()
        
        # Innovation
        y = z - self.H @ self.x
        
        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R
        
        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # Update
        self.x = self.x + K @ y
        self.P = (np.eye(self.state_dim) - K @ self.H) @ self.P
    
    def get_state(self) -> np.ndarray:
        """Get current state estimate"""
        return self.x.copy()
    
    def get_covariance(self) -> np.ndarray:
        """Get current covariance matrix"""
        return self.P.copy()
    
    def reset(self, initial_state: Optional[np.ndarray] = None):
        """Reset filter"""
        if initial_state is not None:
            self.x = np.array(initial_state, dtype=np.float32)
        else:
            self.x = np.zeros(self.state_dim, dtype=np.float32)
        self.P = np.eye(self.state_dim, dtype=np.float32) * 1.0

