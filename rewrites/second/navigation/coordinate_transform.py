"""Coordinate transformation system"""

import numpy as np
from typing import Tuple, Optional
import math


class CoordinateTransformer:
    """Transform coordinates between camera, body, and world frames"""
    
    def __init__(
        self,
        camera_to_body_rotation: Optional[np.ndarray] = None,
        camera_to_body_translation: Optional[np.ndarray] = None,
    ):
        """
        Initialize coordinate transformer
        
        Args:
            camera_to_body_rotation: Rotation matrix (3x3) or quaternion (4,) from camera to body
            camera_to_body_translation: Translation vector (3,) from camera to body
        """
        # Default: identity (no rotation/translation)
        if camera_to_body_rotation is None:
            self.camera_to_body_R = np.eye(3)
        else:
            if camera_to_body_rotation.shape == (3, 3):
                self.camera_to_body_R = camera_to_body_rotation
            elif camera_to_body_rotation.shape == (4,):
                self.camera_to_body_R = self._quaternion_to_rotation_matrix(camera_to_body_rotation)
            else:
                raise ValueError("Invalid rotation format")
        
        if camera_to_body_translation is None:
            self.camera_to_body_t = np.zeros(3)
        else:
            self.camera_to_body_t = np.array(camera_to_body_translation)
    
    def camera_to_body(
        self,
        point_camera: np.ndarray,
    ) -> np.ndarray:
        """
        Transform point from camera frame to body frame
        
        Args:
            point_camera: Point in camera frame [x, y, z]
        
        Returns:
            Point in body frame [x, y, z]
        """
        point_camera = np.array(point_camera)
        if point_camera.shape == (2,):
            # 2D point, assume z=0 or use depth
            point_camera = np.array([point_camera[0], point_camera[1], 1.0])
        
        point_body = self.camera_to_body_R @ point_camera + self.camera_to_body_t
        return point_body
    
    def body_to_world(
        self,
        point_body: np.ndarray,
        body_attitude: Tuple[float, float, float],  # (roll, pitch, yaw) in degrees
        body_position: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Transform point from body frame to world frame
        
        Args:
            point_body: Point in body frame [x, y, z]
            body_attitude: Body attitude (roll, pitch, yaw) in degrees
            body_position: Optional body position in world frame
        
        Returns:
            Point in world frame [x, y, z]
        """
        roll, pitch, yaw = body_attitude
        roll_rad = math.radians(roll)
        pitch_rad = math.radians(pitch)
        yaw_rad = math.radians(yaw)
        
        # Rotation matrix (ZYX Euler angles)
        R_z = self._rotation_matrix_z(yaw_rad)
        R_y = self._rotation_matrix_y(pitch_rad)
        R_x = self._rotation_matrix_x(roll_rad)
        R_body_to_world = R_z @ R_y @ R_x
        
        point_world = R_body_to_world @ np.array(point_body)
        
        if body_position is not None:
            point_world += np.array(body_position)
        
        return point_world
    
    def camera_to_world(
        self,
        point_camera: np.ndarray,
        body_attitude: Tuple[float, float, float],
        body_position: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Transform point from camera frame to world frame"""
        point_body = self.camera_to_body(point_camera)
        return self.body_to_world(point_body, body_attitude, body_position)
    
    def pixel_to_camera(
        self,
        pixel: Tuple[float, float],
        depth: float,
        camera_matrix: np.ndarray,
    ) -> np.ndarray:
        """
        Convert pixel coordinates to camera frame
        
        Args:
            pixel: Pixel coordinates (u, v)
            depth: Depth in meters
            camera_matrix: Camera intrinsic matrix (3x3)
        
        Returns:
            Point in camera frame [x, y, z]
        """
        u, v = pixel
        fx = camera_matrix[0, 0]
        fy = camera_matrix[1, 1]
        cx = camera_matrix[0, 2]
        cy = camera_matrix[1, 2]
        
        x = (u - cx) * depth / fx
        y = (v - cy) * depth / fy
        z = depth
        
        return np.array([x, y, z])
    
    def _rotation_matrix_x(self, angle: float) -> np.ndarray:
        """Rotation matrix around X axis"""
        c, s = math.cos(angle), math.sin(angle)
        return np.array([
            [1, 0, 0],
            [0, c, -s],
            [0, s, c]
        ])
    
    def _rotation_matrix_y(self, angle: float) -> np.ndarray:
        """Rotation matrix around Y axis"""
        c, s = math.cos(angle), math.sin(angle)
        return np.array([
            [c, 0, s],
            [0, 1, 0],
            [-s, 0, c]
        ])
    
    def _rotation_matrix_z(self, angle: float) -> np.ndarray:
        """Rotation matrix around Z axis"""
        c, s = math.cos(angle), math.sin(angle)
        return np.array([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ])
    
    def _quaternion_to_rotation_matrix(self, q: np.ndarray) -> np.ndarray:
        """Convert quaternion to rotation matrix"""
        w, x, y, z = q
        return np.array([
            [1 - 2*(y**2 + z**2), 2*(x*y - z*w), 2*(x*z + y*w)],
            [2*(x*y + z*w), 1 - 2*(x**2 + z**2), 2*(y*z - x*w)],
            [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x**2 + y**2)]
        ])

