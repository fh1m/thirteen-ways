"""Vision-based adaptive PID control"""

import numpy as np
from typing import Optional
from .pid_controller import PIDController


class VisionAdaptivePID:
    """PID controller with vision-based adaptive gains"""
    
    def __init__(
        self,
        kp_base: float = 0.1,
        ki_base: float = 0.01,
        kd_base: float = 0.05,
        vision_gain_scale: float = 1.5,
        min_confidence: float = 0.3,
    ):
        """
        Initialize vision-adaptive PID
        
        Args:
            kp_base: Base proportional gain
            ki_base: Base integral gain
            kd_base: Base derivative gain
            vision_gain_scale: Scale factor for vision confidence
            min_confidence: Minimum confidence to use vision adaptation
        """
        self.kp_base = kp_base
        self.ki_base = ki_base
        self.kd_base = kd_base
        self.vision_gain_scale = vision_gain_scale
        self.min_confidence = min_confidence
        
        # Create PID controllers for each axis
        self.pid_x = PIDController(kp_base, ki_base, kd_base)
        self.pid_y = PIDController(kp_base, ki_base, kd_base)
        self.pid_z = PIDController(kp_base, ki_base, kd_base)
        
        # Current vision confidence
        self.vision_confidence = 0.0
    
    def update(
        self,
        error_x: float,
        error_y: float,
        error_z: float,
        vision_confidence: float = 1.0,
        dt: float = 0.033,
    ) -> tuple:
        """
        Update PID controllers with vision adaptation
        
        Args:
            error_x: X-axis error
            error_y: Y-axis error
            error_z: Z-axis error
            vision_confidence: Vision confidence (0.0 to 1.0)
            dt: Time step
        
        Returns:
            (control_x, control_y, control_z)
        """
        self.vision_confidence = vision_confidence
        
        # Adapt gains based on vision confidence
        if vision_confidence >= self.min_confidence:
            # Higher confidence -> higher gains
            gain_multiplier = 1.0 + (vision_confidence - self.min_confidence) * self.vision_gain_scale
        else:
            # Low confidence -> reduce gains
            gain_multiplier = vision_confidence / self.min_confidence
        
        # Update gains
        kp = self.kp_base * gain_multiplier
        ki = self.ki_base * gain_multiplier
        kd = self.kd_base * gain_multiplier
        
        self.pid_x.kp = kp
        self.pid_x.ki = ki
        self.pid_x.kd = kd
        
        self.pid_y.kp = kp
        self.pid_y.ki = ki
        self.pid_y.kd = kd
        
        self.pid_z.kp = kp
        self.pid_z.ki = ki
        self.pid_z.kd = kd
        
        # Compute control outputs
        control_x = self.pid_x.update(error_x, dt)
        control_y = self.pid_y.update(error_y, dt)
        control_z = self.pid_z.update(error_z, dt)
        
        return (control_x, control_y, control_z)
    
    def reset(self):
        """Reset all PID controllers"""
        self.pid_x.reset()
        self.pid_y.reset()
        self.pid_z.reset()
        self.vision_confidence = 0.0


class MultiAxisCoordinator:
    """Coordinate multi-axis control"""
    
    def __init__(self):
        """Initialize coordinator"""
        self.vision_pid = VisionAdaptivePID()
    
    def coordinate_control(
        self,
        errors: Dict[str, float],
        vision_confidence: float = 1.0,
        dt: float = 0.033,
    ) -> Dict[str, float]:
        """
        Coordinate multi-axis control
        
        Args:
            errors: Dictionary with 'x', 'y', 'z' errors
            vision_confidence: Vision confidence
            dt: Time step
        
        Returns:
            Dictionary with 'x', 'y', 'z' control outputs
        """
        error_x = errors.get('x', 0.0)
        error_y = errors.get('y', 0.0)
        error_z = errors.get('z', 0.0)
        
        control_x, control_y, control_z = self.vision_pid.update(
            error_x, error_y, error_z, vision_confidence, dt
        )
        
        return {
            'x': control_x,
            'y': control_y,
            'z': control_z,
        }

