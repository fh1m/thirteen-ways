"""
Fusion Layer - Sensor Fusion with Quaternion-Based Attitude Estimation

This module handles:
- Quaternion-based rotation representations
- Weighted sensor fusion (front + down cameras)
- Confidence-based weighting
- State estimation and smoothing
"""

import math
import numpy as np
from typing import Tuple, Optional, List
from collections import deque


class QuaternionUtils:
    """Utility functions for quaternion operations"""

    @staticmethod
    def yaw_pitch_roll_to_quaternion(
        yaw_deg: float, pitch_deg: float = 0.0, roll_deg: float = 0.0
    ) -> Tuple[float, float, float, float]:
        """
        Convert Euler angles (YPR) to quaternion.
        
        Args:
            yaw_deg: Yaw in degrees
            pitch_deg: Pitch in degrees (default 0)
            roll_deg: Roll in degrees (default 0)
            
        Returns:
            (qw, qx, qy, qz)
        """
        yaw = math.radians(yaw_deg)
        pitch = math.radians(pitch_deg)
        roll = math.radians(roll_deg)
        
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)
        
        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy
        
        return (qw, qx, qy, qz)

    @staticmethod
    def quaternion_to_yaw_deg(
        q: Tuple[float, float, float, float]
    ) -> float:
        """
        Extract yaw angle from quaternion.
        
        Args:
            q: (qw, qx, qy, qz)
            
        Returns:
            Yaw in degrees
        """
        qw, qx, qy, qz = q
        siny_cosp = 2 * (qw * qz + qx * qy)
        cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
        yaw = math.degrees(math.atan2(siny_cosp, cosy_cosp))
        return yaw

    @staticmethod
    def quaternion_to_pitch_deg(
        q: Tuple[float, float, float, float]
    ) -> float:
        """
        Extract pitch angle from quaternion.
        
        Args:
            q: (qw, qx, qy, qz)
            
        Returns:
            Pitch in degrees
        """
        qw, qx, qy, qz = q
        sinp = 2 * (qw * qy - qz * qx)
        sinp = max(-1.0, min(1.0, sinp))
        pitch = math.degrees(math.asin(sinp))
        return pitch

    @staticmethod
    def slerp_quaternion(
        q1: Tuple[float, float, float, float],
        q2: Tuple[float, float, float, float],
        t: float,
    ) -> Tuple[float, float, float, float]:
        """
        Spherical linear interpolation between two quaternions.
        
        Args:
            q1: First quaternion
            q2: Second quaternion
            t: Interpolation factor [0, 1]
            
        Returns:
            Interpolated quaternion
        """
        qw1, qx1, qy1, qz1 = q1
        qw2, qx2, qy2, qz2 = q2
        
        dot = qw1 * qw2 + qx1 * qx2 + qy1 * qy2 + qz1 * qz2
        
        if dot < 0.0:
            qw2, qx2, qy2, qz2 = -qw2, -qx2, -qy2, -qz2
            dot = -dot
        
        if dot > 0.9995:
            # Linear interpolation
            qw = qw1 + t * (qw2 - qw1)
            qx = qx1 + t * (qx2 - qx1)
            qy = qy1 + t * (qy2 - qy1)
            qz = qz1 + t * (qz2 - qz1)
            norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) + 1e-9
            return (qw / norm, qx / norm, qy / norm, qz / norm)
        
        theta_0 = math.acos(max(min(dot, 1.0), -1.0))
        sin_theta_0 = math.sin(theta_0)
        theta = theta_0 * t
        sin_theta = math.sin(theta)
        s0 = math.cos(theta) - dot * sin_theta / (sin_theta_0 + 1e-9)
        s1 = sin_theta / (sin_theta_0 + 1e-9)
        
        qw = s0 * qw1 + s1 * qw2
        qx = s0 * qx1 + s1 * qx2
        qy = s0 * qy1 + s1 * qy2
        qz = s0 * qz1 + s1 * qz2
        
        return (qw, qx, qy, qz)


class SensorFusion:
    """Weighted fusion of multiple sensors"""

    def __init__(self):
        """Initialize fusion engine."""
        self.heading_history = deque(maxlen=100)
        self.confidence_history = deque(maxlen=100)

    def fuse_heading(
        self,
        front_heading: Optional[float] = None,
        front_confidence: float = 0.0,
        down_heading: Optional[float] = None,
        down_confidence: float = 0.0,
    ) -> Tuple[Optional[float], float]:
        """
        Fuse front and down heading estimates with confidence weighting.
        
        Args:
            front_heading: Front camera heading (degrees)
            front_confidence: Front camera confidence [0, 1]
            down_heading: Down camera heading (degrees)
            down_confidence: Down camera confidence [0, 1]
            
        Returns:
            (fused_heading_deg, fused_confidence)
        """
        # Clip confidences to valid range
        wf = max(0.05, min(1.0, front_confidence))
        wd = max(0.05, min(1.0, down_confidence))
        
        # Create quaternions (yaw-only)
        q_front = None
        q_down = None
        
        if front_heading is not None:
            q_front = QuaternionUtils.yaw_pitch_roll_to_quaternion(front_heading, 0.0, 0.0)
        
        if down_heading is not None:
            q_down = QuaternionUtils.yaw_pitch_roll_to_quaternion(down_heading, 0.0, 0.0)
        
        # Fusion logic
        if q_front and q_down:
            # Both available: SLERP with weighting
            t = wd / (wf + wd + 1e-9)
            q_fused = QuaternionUtils.slerp_quaternion(q_front, q_down, t)
            fused_yaw = QuaternionUtils.quaternion_to_yaw_deg(q_fused)
            fused_conf = (wf + wd) / 2.0
            return fused_yaw, fused_conf
        elif q_front:
            # Front only
            return front_heading, wf
        elif q_down:
            # Down only
            return down_heading, wd
        else:
            # Neither available
            return None, 0.0

    def fuse_multiple_headings(
        self, heading_estimates: List[Tuple[Optional[float], float]]
    ) -> Tuple[Optional[float], float]:
        """
        Fuse multiple heading estimates with confidence weights.
        
        Args:
            heading_estimates: List of (heading_deg, confidence) tuples
            
        Returns:
            (fused_heading_deg, fused_confidence)
        """
        valid_estimates = [
            (h, c) for h, c in heading_estimates if h is not None and c > 0.05
        ]
        
        if not valid_estimates:
            return None, 0.0
        
        if len(valid_estimates) == 1:
            return valid_estimates[0]
        
        # Weighted average
        headings = np.array([h for h, _ in valid_estimates])
        confidences = np.array([c for _, c in valid_estimates])
        
        # Circular mean for heading
        angles_rad = np.deg2rad(headings)
        weights = confidences / np.sum(confidences)
        
        sin_sum = np.sum(weights * np.sin(angles_rad))
        cos_sum = np.sum(weights * np.cos(angles_rad))
        fused_heading = np.rad2deg(np.arctan2(sin_sum, cos_sum))
        fused_conf = np.mean(confidences)
        
        self.heading_history.append(fused_heading)
        self.confidence_history.append(fused_conf)
        
        return fused_heading, fused_conf


class PIDController:
    """PID control for navigation"""

    def __init__(
        self, kp=0.1, ki=0.01, kd=0.05, windup_guard=20.0, output_limits=(-1.0, 1.0)
    ):
        """
        Initialize PID controller.
        
        Args:
            kp: Proportional gain
            ki: Integral gain
            kd: Derivative gain
            windup_guard: Anti-windup limit
            output_limits: (min, max) output range
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.previous_error = 0.0
        self.integral = 0.0
        self.windup_guard = windup_guard
        self.output_limits = output_limits
        
        # Performance tracking
        self.errors_history = deque(maxlen=100)
        self.p_term = 0.0
        self.i_term = 0.0
        self.d_term = 0.0
        self.last_time = None
        
        import time
        self.last_time = time.time()

    def compute(self, setpoint: float, process_variable: float) -> float:
        """
        Compute PID control output.
        
        Args:
            setpoint: Desired value
            process_variable: Current measured value
            
        Returns:
            Control output
        """
        import time
        
        current_time = time.time()
        delta_time = current_time - self.last_time
        if delta_time <= 0:
            delta_time = 0.001

        error = setpoint - process_variable
        self.errors_history.append(error)

        self.integral += error * delta_time
        self.integral = np.clip(self.integral, -self.windup_guard, self.windup_guard)

        derivative = (error - self.previous_error) / delta_time if delta_time > 0 else 0

        self.p_term = self.kp * error
        self.i_term = self.ki * self.integral
        self.d_term = self.kd * derivative

        output = self.p_term + self.i_term + self.d_term
        output = np.clip(output, self.output_limits[0], self.output_limits[1])

        self.previous_error = error
        self.last_time = current_time

        return output

    def reset(self):
        """Reset controller state."""
        import time
        self.previous_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()
        self.errors_history.clear()
        self.p_term = 0.0
        self.i_term = 0.0
        self.d_term = 0.0

    def tune(self, kp: Optional[float] = None, ki: Optional[float] = None, kd: Optional[float] = None):
        """
        Tune PID gains.
        
        Args:
            kp: New proportional gain
            ki: New integral gain
            kd: New derivative gain
        """
        if kp is not None:
            self.kp = kp
        if ki is not None:
            self.ki = ki
        if kd is not None:
            self.kd = kd
        self.reset()
