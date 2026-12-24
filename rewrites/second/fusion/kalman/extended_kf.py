"""Extended Kalman Filter for non-linear systems"""

import numpy as np
from typing import Callable, Optional
from .standard_kf import StandardKalmanFilter


class ExtendedKalmanFilter(StandardKalmanFilter):
    """Extended Kalman Filter for non-linear state estimation"""
    
    def __init__(
        self,
        state_dim: int,
        measurement_dim: int,
        process_noise: float = 0.1,
        measurement_noise: float = 0.1,
        f_func: Optional[Callable] = None,
        h_func: Optional[Callable] = None,
    ):
        """
        Initialize Extended Kalman Filter
        
        Args:
            state_dim: Dimension of state vector
            measurement_dim: Dimension of measurement vector
            process_noise: Process noise covariance
            measurement_noise: Measurement noise covariance
            f_func: State transition function (non-linear)
            h_func: Measurement function (non-linear)
        """
        super().__init__(state_dim, measurement_dim, process_noise, measurement_noise)
        
        self.f_func = f_func  # Non-linear state transition
        self.h_func = h_func  # Non-linear measurement
    
    def predict(self):
        """Predict next state using non-linear model"""
        if self.f_func is not None:
            # Use non-linear state transition
            self.x = self.f_func(self.x)
            # Linearize around current state for covariance
            F = self._compute_jacobian_f(self.x)
            self.P = F @ self.P @ F.T + self.Q
        else:
            # Fall back to linear prediction
            super().predict()
    
    def update(self, z: np.ndarray):
        """
        Update state with measurement using non-linear model
        
        Args:
            z: Measurement vector
        """
        z = np.array(z, dtype=np.float32).flatten()
        
        if self.h_func is not None:
            # Use non-linear measurement
            h_x = self.h_func(self.x)
            y = z - h_x
            
            # Linearize around current state
            H = self._compute_jacobian_h(self.x)
        else:
            # Fall back to linear update
            h_x = self.H @ self.x
            y = z - h_x
            H = self.H
        
        # Innovation covariance
        S = H @ self.P @ H.T + self.R
        
        # Kalman gain
        K = self.P @ H.T @ np.linalg.inv(S)
        
        # Update
        self.x = self.x + K @ y
        self.P = (np.eye(self.state_dim) - K @ H) @ self.P
    
    def _compute_jacobian_f(self, x: np.ndarray) -> np.ndarray:
        """Compute Jacobian of state transition function"""
        if self.f_func is None:
            return self.F
        
        # Numerical Jacobian
        epsilon = 1e-6
        jacobian = np.zeros((self.state_dim, self.state_dim), dtype=np.float32)
        
        f_x = self.f_func(x)
        
        for i in range(self.state_dim):
            x_perturbed = x.copy()
            x_perturbed[i] += epsilon
            f_perturbed = self.f_func(x_perturbed)
            jacobian[:, i] = (f_perturbed - f_x) / epsilon
        
        return jacobian
    
    def _compute_jacobian_h(self, x: np.ndarray) -> np.ndarray:
        """Compute Jacobian of measurement function"""
        if self.h_func is None:
            return self.H
        
        # Numerical Jacobian
        epsilon = 1e-6
        jacobian = np.zeros((self.measurement_dim, self.state_dim), dtype=np.float32)
        
        h_x = self.h_func(x)
        
        for i in range(self.state_dim):
            x_perturbed = x.copy()
            x_perturbed[i] += epsilon
            h_perturbed = self.h_func(x_perturbed)
            jacobian[:, i] = (h_perturbed - h_x) / epsilon
        
        return jacobian

