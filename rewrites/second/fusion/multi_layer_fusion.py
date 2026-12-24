"""Multi-layer fusion system for comprehensive navigation state"""

import numpy as np
from typing import Dict, Optional, List
from collections import deque
import time
from .kalman.extended_kf import ExtendedKalmanFilter
from .quaternion_fusion import quaternion_multiply, quaternion_to_euler, euler_to_quaternion


class MultiLayerFusion:
    """Multi-layer fusion system"""
    
    def __init__(self):
        """Initialize multi-layer fusion"""
        # Layer 1: Detection fusion (handled by trackers)
        # Layer 2: Depth fusion (handled by DepthFusionEKF)
        # Layer 3: Feature fusion (handled by temporal memory)
        # Layer 4: Pure CV fusion (front + down)
        # Layer 5: Sensor fusion (INS + DVL + Bar30)
        # Layer 6: Final vision-sensor fusion
        
        # EKF for attitude fusion
        # State: [roll, pitch, yaw, roll_rate, pitch_rate, yaw_rate]
        self.attitude_ekf = ExtendedKalmanFilter(
            state_dim=6,
            measurement_dim=3,
            process_noise=0.1,
            measurement_noise=0.05,
        )
        self.attitude_ekf.x = np.zeros(6)
        self.attitude_ekf.P = np.eye(6) * 1.0
        
        # Confidence weights
        self.weights = {
            'ins': 0.4,
            'pixhawk': 0.3,
            'front_cv': 0.15,
            'down_cv': 0.15,
        }
        
        # History
        self.fused_attitude_history = deque(maxlen=100)
        self.confidence_history = deque(maxlen=100)
    
    def fuse_attitude(
        self,
        ins_attitude: Optional[Dict] = None,
        pixhawk_attitude: Optional[Dict] = None,
        front_cv_attitude: Optional[Dict] = None,
        down_cv_attitude: Optional[Dict] = None,
        dt: float = 0.1,
    ) -> Dict:
        """
        Fuse attitude from multiple sources
        
        Args:
            ins_attitude: Attitude from INS {'roll', 'pitch', 'yaw', 'confidence'}
            pixhawk_attitude: Attitude from Pixhawk {'roll', 'pitch', 'yaw', 'confidence'}
            front_cv_attitude: Attitude from front CV {'yaw', 'heading', 'confidence'}
            down_cv_attitude: Attitude from down CV {'heading', 'confidence'}
            dt: Time step
        
        Returns:
            Fused attitude {'roll', 'pitch', 'yaw', 'confidence'}
        """
        # Collect valid measurements
        measurements = []
        weights = []
        
        if ins_attitude and ins_attitude.get('confidence', 0) > 0.5:
            measurements.append([
                ins_attitude['roll'],
                ins_attitude['pitch'],
                ins_attitude['yaw']
            ])
            weights.append(self.weights['ins'] * ins_attitude.get('confidence', 1.0))
        
        if pixhawk_attitude and pixhawk_attitude.get('confidence', 0) > 0.5:
            measurements.append([
                pixhawk_attitude['roll'],
                pixhawk_attitude['pitch'],
                pixhawk_attitude['yaw']
            ])
            weights.append(self.weights['pixhawk'] * pixhawk_attitude.get('confidence', 1.0))
        
        # Convert CV headings to attitude (simplified - assumes level pitch/roll)
        if front_cv_attitude and front_cv_attitude.get('confidence', 0) > 0.5:
            yaw = front_cv_attitude.get('yaw') or front_cv_attitude.get('heading', 0)
            measurements.append([0.0, 0.0, yaw])
            weights.append(self.weights['front_cv'] * front_cv_attitude.get('confidence', 1.0))
        
        if down_cv_attitude and down_cv_attitude.get('confidence', 0) > 0.5:
            heading = down_cv_attitude.get('heading', 0)
            measurements.append([0.0, 0.0, heading])
            weights.append(self.weights['down_cv'] * down_cv_attitude.get('confidence', 1.0))
        
        if len(measurements) == 0:
            return {
                'roll': 0.0,
                'pitch': 0.0,
                'yaw': 0.0,
                'confidence': 0.0,
            }
        
        # Normalize weights
        total_weight = sum(weights)
        if total_weight > 0:
            weights = [w / total_weight for w in weights]
        
        # Weighted average (simplified - proper quaternion fusion would be better)
        measurements = np.array(measurements)
        weights = np.array(weights).reshape(-1, 1)
        
        fused_attitude = np.sum(measurements * weights, axis=0)
        
        # Calculate confidence
        confidence = min(1.0, total_weight)
        
        # Update EKF
        self.attitude_ekf.F = np.eye(6)
        self.attitude_ekf.F[0, 3] = dt
        self.attitude_ekf.F[1, 4] = dt
        self.attitude_ekf.F[2, 5] = dt
        
        self.attitude_ekf.H = np.zeros((3, 6))
        self.attitude_ekf.H[0, 0] = 1.0
        self.attitude_ekf.H[1, 1] = 1.0
        self.attitude_ekf.H[2, 2] = 1.0
        
        self.attitude_ekf.predict()
        self.attitude_ekf.update(fused_attitude)
        
        # Get fused state
        fused_roll = float(self.attitude_ekf.x[0])
        fused_pitch = float(self.attitude_ekf.x[1])
        fused_yaw = float(self.attitude_ekf.x[2])
        
        result = {
            'roll': fused_roll,
            'pitch': fused_pitch,
            'yaw': fused_yaw,
            'roll_rate': float(self.attitude_ekf.x[3]),
            'pitch_rate': float(self.attitude_ekf.x[4]),
            'yaw_rate': float(self.attitude_ekf.x[5]),
            'confidence': confidence,
        }
        
        self.fused_attitude_history.append(result)
        self.confidence_history.append(confidence)
        
        return result
    
    def fuse_velocity(
        self,
        dvl_velocity: Optional[Dict] = None,
        pixhawk_velocity: Optional[Dict] = None,
        cv_velocity: Optional[Dict] = None,
    ) -> Dict:
        """Fuse velocity from multiple sources"""
        velocities = []
        weights = []
        
        if dvl_velocity:
            velocities.append([dvl_velocity.get('vx', 0), dvl_velocity.get('vy', 0), dvl_velocity.get('vz', 0)])
            weights.append(0.5 * dvl_velocity.get('confidence', 1.0))
        
        if pixhawk_velocity:
            velocities.append([pixhawk_velocity.get('vx', 0), pixhawk_velocity.get('vy', 0), pixhawk_velocity.get('vz', 0)])
            weights.append(0.3 * pixhawk_velocity.get('confidence', 1.0))
        
        if cv_velocity:
            velocities.append([cv_velocity.get('vx', 0), cv_velocity.get('vy', 0), cv_velocity.get('vz', 0)])
            weights.append(0.2 * cv_velocity.get('confidence', 1.0))
        
        if len(velocities) == 0:
            return {'vx': 0.0, 'vy': 0.0, 'vz': 0.0, 'confidence': 0.0}
        
        total_weight = sum(weights)
        if total_weight > 0:
            weights = [w / total_weight for w in weights]
        
        velocities = np.array(velocities)
        weights = np.array(weights).reshape(-1, 1)
        
        fused_velocity = np.sum(velocities * weights, axis=0)
        
        return {
            'vx': float(fused_velocity[0]),
            'vy': float(fused_velocity[1]),
            'vz': float(fused_velocity[2]),
            'confidence': min(1.0, total_weight),
        }
    
    def get_fused_attitude(self) -> Optional[Dict]:
        """Get latest fused attitude"""
        if len(self.fused_attitude_history) > 0:
            return self.fused_attitude_history[-1]
        return None
    
    def reset(self):
        """Reset fusion state"""
        self.attitude_ekf.x = np.zeros(6)
        self.attitude_ekf.P = np.eye(6) * 1.0
        self.fused_attitude_history.clear()
        self.confidence_history.clear()

