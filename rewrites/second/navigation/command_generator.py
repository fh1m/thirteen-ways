"""Navigation command generation from detections"""

import numpy as np
import math
from typing import List, Dict, Optional, Tuple
from .coordinate_transform import CoordinateTransformer


class NavigationCommandGenerator:
    """Generate navigation commands from detections"""
    
    def __init__(
        self,
        coordinate_transformer: Optional[CoordinateTransformer] = None,
    ):
        """
        Initialize command generator
        
        Args:
            coordinate_transformer: Coordinate transformer for frame conversions
        """
        self.coord_transformer = coordinate_transformer or CoordinateTransformer()
    
    def detection_to_waypoint(
        self,
        detection: Dict,
        depth: float,
        camera_matrix: np.ndarray,
        body_attitude: Tuple[float, float, float],
        body_position: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Convert detection to waypoint
        
        Args:
            detection: Detection with 'bbox' or 'center'
            depth: Depth to object
            camera_matrix: Camera intrinsic matrix
            body_attitude: Body attitude (roll, pitch, yaw)
            body_position: Current body position
        
        Returns:
            Waypoint dictionary with 'x', 'y', 'z', 'yaw'
        """
        # Get detection center
        if 'center' in detection:
            pixel = detection['center']
        elif 'bbox' in detection:
            bbox = detection['bbox']
            pixel = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
        else:
            return {'x': 0, 'y': 0, 'z': 0, 'yaw': 0}
        
        # Convert pixel to camera frame
        point_camera = self.coord_transformer.pixel_to_camera(
            pixel, depth, camera_matrix
        )
        
        # Convert to world frame
        point_world = self.coord_transformer.camera_to_world(
            point_camera, body_attitude, body_position
        )
        
        # Calculate yaw to point at object
        yaw = math.atan2(point_world[1], point_world[0])
        
        return {
            'x': float(point_world[0]),
            'y': float(point_world[1]),
            'z': float(point_world[2]),
            'yaw': math.degrees(yaw),
        }
    
    def generate_thruster_commands(
        self,
        target_position: np.ndarray,
        current_position: np.ndarray,
        target_yaw: float,
        current_yaw: float,
        max_thrust: float = 1.0,
    ) -> Dict:
        """
        Generate thruster commands to reach target
        
        Args:
            target_position: Target position [x, y, z]
            current_position: Current position [x, y, z]
            target_yaw: Target yaw angle (degrees)
            current_yaw: Current yaw angle (degrees)
            max_thrust: Maximum thrust (normalized 0-1)
        
        Returns:
            Thruster commands dictionary
        """
        # Calculate position error
        error = np.array(target_position) - np.array(current_position)
        
        # Calculate yaw error
        yaw_error = target_yaw - current_yaw
        # Normalize to [-180, 180]
        while yaw_error > 180:
            yaw_error -= 360
        while yaw_error < -180:
            yaw_error += 360
        
        # Simple thruster model (6-DOF AUV)
        # This is simplified - actual implementation depends on AUV configuration
        forward_thrust = np.clip(error[0] * 0.1, -max_thrust, max_thrust)
        lateral_thrust = np.clip(error[1] * 0.1, -max_thrust, max_thrust)
        vertical_thrust = np.clip(error[2] * 0.1, -max_thrust, max_thrust)
        yaw_thrust = np.clip(yaw_error * 0.01, -max_thrust, max_thrust)
        
        return {
            'forward': float(forward_thrust),
            'lateral': float(lateral_thrust),
            'vertical': float(vertical_thrust),
            'yaw': float(yaw_thrust),
        }
    
    def generate_path_commands(
        self,
        waypoints: List[Dict],
        current_position: np.ndarray,
        current_yaw: float,
    ) -> List[Dict]:
        """
        Generate commands for a path of waypoints
        
        Args:
            waypoints: List of waypoint dictionaries
            current_position: Current position
            current_yaw: Current yaw
        
        Returns:
            List of thruster command dictionaries
        """
        commands = []
        
        for waypoint in waypoints:
            target_pos = np.array([waypoint['x'], waypoint['y'], waypoint['z']])
            target_yaw = waypoint.get('yaw', current_yaw)
            
            cmd = self.generate_thruster_commands(
                target_pos,
                current_position,
                target_yaw,
                current_yaw,
            )
            commands.append(cmd)
            
            # Update current position (simplified)
            current_position = target_pos
            current_yaw = target_yaw
        
        return commands

