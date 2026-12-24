"""Depth fusion using Extended Kalman Filter"""

import numpy as np
from typing import Optional, Tuple
from collections import deque
import time
from .kalman.extended_kf import ExtendedKalmanFilter
from deep_learning.depth_calibration import MetricCalibrator, DepthRefiner


class DepthFusionEKF:
    """Fuse depth from multiple sources using EKF"""
    
    def __init__(
        self,
        process_noise: float = 0.1,
        measurement_noise: float = 0.05,
    ):
        """
        Initialize depth fusion EKF
        
        Args:
            process_noise: Process noise covariance
            measurement_noise: Measurement noise covariance
        """
        # State: [depth, depth_rate]
        self.ekf = ExtendedKalmanFilter(
            state_dim=2,
            measurement_dim=1,
            process_noise=process_noise,
            measurement_noise=measurement_noise,
        )
        
        # Initialize state
        self.ekf.x = np.array([0.0, 0.0])  # [depth, depth_rate]
        self.ekf.P = np.eye(2) * 1.0
        
        # Calibrator and refiner
        self.calibrator = MetricCalibrator()
        self.refiner = DepthRefiner()
        
        # History
        self.depth_history: deque = deque(maxlen=100)
        self.confidence_history: deque = deque(maxlen=100)
    
    def update(
        self,
        mono_depth: Optional[float],
        bar30_depth: Optional[float],
        dvl_altitude: Optional[float],
        dt: float = 0.1,
    ) -> Tuple[Optional[float], float]:
        """
        Update depth estimate
        
        Args:
            mono_depth: Monocular depth (relative, needs calibration)
            bar30_depth: Bar30 depth (metric)
            dvl_altitude: DVL altitude from bottom (metric)
            dt: Time step
        
        Returns:
            (fused_depth, confidence)
        """
        # Calibrate monocular depth if we have sensor reference
        calibrated_mono = None
        if mono_depth and mono_depth > 0:
            if bar30_depth and bar30_depth > 0:
                # Use Bar30 as reference for calibration
                self.calibrator.add_calibration_point(mono_depth, bar30_depth)
            
            if self.calibrator.is_calibrated():
                calibrated_mono = self.calibrator.calibrate_depth(mono_depth)
        
        # Refine depth from multiple sources
        refined_depth, confidence = self.refiner.refine_depth(
            calibrated_mono,
            bar30_depth,
            dvl_altitude
        )
        
        if refined_depth is None:
            return None, 0.0
        
        # Update EKF
        # State transition: depth = depth + depth_rate * dt
        F = np.array([
            [1.0, dt],
            [0.0, 1.0]
        ])
        self.ekf.F = F
        
        # Measurement: we observe depth
        H = np.array([[1.0, 0.0]])
        self.ekf.H = H
        
        # Predict
        self.ekf.predict()
        
        # Update with refined depth
        z = np.array([refined_depth])
        self.ekf.update(z)
        
        # Get fused depth
        fused_depth = float(self.ekf.x[0])
        depth_rate = float(self.ekf.x[1])
        
        # Store history
        self.depth_history.append(fused_depth)
        self.confidence_history.append(confidence)
        
        return fused_depth, confidence
    
    def get_depth(self) -> Optional[float]:
        """Get current depth estimate"""
        if len(self.depth_history) > 0:
            return self.depth_history[-1]
        return None
    
    def get_depth_rate(self) -> float:
        """Get current depth rate (vertical velocity)"""
        return float(self.ekf.x[1])
    
    def reset(self):
        """Reset fusion state"""
        self.ekf.x = np.array([0.0, 0.0])
        self.ekf.P = np.eye(2) * 1.0
        self.depth_history.clear()
        self.confidence_history.clear()
        self.calibrator.reset()

