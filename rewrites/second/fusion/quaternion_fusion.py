"""Quaternion-based fusion of front and down camera heading estimates"""

import math
from typing import Optional, Tuple


class QuaternionFusion:
    """Fuse heading estimates from multiple sources using quaternion interpolation"""
    
    @staticmethod
    def yaw_pitch_roll_to_quaternion(yaw_deg: float, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> Tuple[float, float, float, float]:
        """Convert Euler angles to quaternion"""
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
    def quaternion_to_yaw_deg(q: Tuple[float, float, float, float]) -> float:
        """Extract yaw angle from quaternion"""
        qw, qx, qy, qz = q
        # yaw (z-axis rotation)
        siny_cosp = 2 * (qw * qz + qx * qy)
        cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
        yaw = math.degrees(math.atan2(siny_cosp, cosy_cosp))
        return yaw
    
    @staticmethod
    def slerp_quaternion(q1: Tuple[float, float, float, float], q2: Tuple[float, float, float, float], t: float) -> Tuple[float, float, float, float]:
        """Spherical linear interpolation between two quaternions"""
        qw1, qx1, qy1, qz1 = q1
        qw2, qx2, qy2, qz2 = q2
        
        dot = qw1 * qw2 + qx1 * qx2 + qy1 * qy2 + qz1 * qz2
        
        if dot < 0.0:
            qw2, qx2, qy2, qz2 = -qw2, -qx2, -qy2, -qz2
            dot = -dot
        
        if dot > 0.9995:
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
    
    @staticmethod
    def fuse_headings(
        front_heading: Optional[float],
        front_conf: float,
        down_heading: Optional[float],
        down_conf: float
    ) -> Tuple[Optional[float], str]:
        """Fuse front and down camera headings using quaternion interpolation"""
        if front_heading is None and down_heading is None:
            return None, "Fused: N/A"
        
        # Create quaternions (yaw-only)
        if front_heading is None:
            q_front = None
            wf = 0.0
        else:
            q_front = QuaternionFusion.yaw_pitch_roll_to_quaternion(front_heading, 0.0, 0.0)
            wf = max(0.05, min(1.0, front_conf))
        
        if down_heading is None:
            q_down = None
            wd = 0.0
        else:
            q_down = QuaternionFusion.yaw_pitch_roll_to_quaternion(down_heading, 0.0, 0.0)
            wd = max(0.05, min(1.0, down_conf))
        
        if q_front and q_down:
            t = wd / (wf + wd + 1e-9)
            q_fused = QuaternionFusion.slerp_quaternion(q_front, q_down, t)
            fused_yaw = QuaternionFusion.quaternion_to_yaw_deg(q_fused)
            fused_text = f"Fused Heading: {fused_yaw:+.1f}°  (wf={wf:.2f}, wd={wd:.2f})"
            return fused_yaw, fused_text
        elif q_front:
            fused_yaw = front_heading
            fused_text = f"Fused Heading (front): {fused_yaw:+.1f}°"
            return fused_yaw, fused_text
        elif q_down:
            fused_yaw = down_heading
            fused_text = f"Fused Heading (down): {fused_yaw:+.1f}°"
            return fused_yaw, fused_text
        
        return None, "Fused: N/A"

