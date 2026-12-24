"""Mock sensor data generators for testing"""

import time
import random
import numpy as np
from typing import Optional
from .sensor_data import (
    AttitudeData,
    VelocityData,
    DepthData,
    PositionData,
)


class MockPixhawk:
    """Mock Pixhawk data generator"""
    
    def __init__(self, update_rate: float = 10.0):
        """
        Initialize mock Pixhawk
        
        Args:
            update_rate: Update rate in Hz
        """
        self.update_rate = update_rate
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
    
    def get_attitude(self) -> AttitudeData:
        """Generate mock attitude data"""
        # Add small random variations
        self.roll += random.uniform(-0.5, 0.5)
        self.pitch += random.uniform(-0.5, 0.5)
        self.yaw += random.uniform(-1.0, 1.0)
        
        # Keep within reasonable bounds
        self.roll = np.clip(self.roll, -30, 30)
        self.pitch = np.clip(self.pitch, -30, 30)
        self.yaw = self.yaw % 360
        
        return AttitudeData(
            timestamp=time.time(),
            confidence=0.95,
            roll=self.roll,
            pitch=self.pitch,
            yaw=self.yaw,
            roll_rate=random.uniform(-5, 5),
            pitch_rate=random.uniform(-5, 5),
            yaw_rate=random.uniform(-10, 10),
            source="pixhawk_mock"
        )
    
    def get_position(self) -> PositionData:
        """Generate mock position data"""
        # Simulate slow movement
        self.x += random.uniform(-0.1, 0.1)
        self.y += random.uniform(-0.1, 0.1)
        self.z += random.uniform(-0.05, 0.05)
        
        return PositionData(
            timestamp=time.time(),
            confidence=0.9,
            x=self.x,
            y=self.y,
            z=self.z,
            coordinate_system="local"
        )


class MockDVL:
    """Mock DVL data generator"""
    
    def __init__(self, update_rate: float = 10.0):
        """
        Initialize mock DVL
        
        Args:
            update_rate: Update rate in Hz
        """
        self.update_rate = update_rate
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.altitude = 2.0  # 2m from bottom
    
    def get_velocity(self) -> VelocityData:
        """Generate mock velocity data"""
        # Add small random variations
        self.vx += random.uniform(-0.05, 0.05)
        self.vy += random.uniform(-0.05, 0.05)
        self.vz += random.uniform(-0.02, 0.02)
        
        # Keep within reasonable bounds
        self.vx = np.clip(self.vx, -2.0, 2.0)
        self.vy = np.clip(self.vy, -2.0, 2.0)
        self.vz = np.clip(self.vz, -1.0, 1.0)
        
        # Altitude varies slightly
        self.altitude += random.uniform(-0.05, 0.05)
        self.altitude = np.clip(self.altitude, 0.5, 5.0)
        
        return VelocityData(
            timestamp=time.time(),
            confidence=0.9,
            vx=self.vx,
            vy=self.vy,
            vz=self.vz,
            altitude=self.altitude,
            beam_count=4
        )


class MockBar30:
    """Mock Bar30 depth sensor data generator"""
    
    def __init__(self, update_rate: float = 10.0, initial_depth: float = 1.0):
        """
        Initialize mock Bar30
        
        Args:
            update_rate: Update rate in Hz
            initial_depth: Initial depth in meters
        """
        self.update_rate = update_rate
        self.depth = initial_depth
        self.temperature = 20.0  # 20°C
    
    def get_depth(self) -> DepthData:
        """Generate mock depth data"""
        # Simulate depth changes
        self.depth += random.uniform(-0.05, 0.05)
        self.depth = max(0.0, self.depth)  # Depth cannot be negative
        
        # Temperature varies slightly
        self.temperature += random.uniform(-0.1, 0.1)
        self.temperature = np.clip(self.temperature, 15.0, 25.0)
        
        # Calculate pressure from depth (simplified)
        atmospheric_pressure = 101325  # Pa
        water_density = 1000  # kg/m^3
        gravity = 9.81  # m/s^2
        pressure = atmospheric_pressure + (self.depth * water_density * gravity)
        
        return DepthData(
            timestamp=time.time(),
            confidence=0.95,
            depth=self.depth,
            pressure=pressure,
            temperature=self.temperature,
            compensated=True
        )


class MockINS:
    """Mock INS data generator"""
    
    def __init__(self, update_rate: float = 100.0):
        """
        Initialize mock INS
        
        Args:
            update_rate: Update rate in Hz (INS typically high rate)
        """
        self.update_rate = update_rate
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
    
    def get_attitude(self) -> AttitudeData:
        """Generate mock attitude data"""
        # Add small random variations (INS is more stable than Pixhawk)
        self.roll += random.uniform(-0.2, 0.2)
        self.pitch += random.uniform(-0.2, 0.2)
        self.yaw += random.uniform(-0.5, 0.5)
        
        # Keep within reasonable bounds
        self.roll = np.clip(self.roll, -30, 30)
        self.pitch = np.clip(self.pitch, -30, 30)
        self.yaw = self.yaw % 360
        
        return AttitudeData(
            timestamp=time.time(),
            confidence=0.98,  # INS typically has higher confidence
            roll=self.roll,
            pitch=self.pitch,
            yaw=self.yaw,
            roll_rate=random.uniform(-2, 2),
            pitch_rate=random.uniform(-2, 2),
            yaw_rate=random.uniform(-5, 5),
            uncertainty_roll=0.1,
            uncertainty_pitch=0.1,
            uncertainty_yaw=0.2,
            source="ins_mock"
        )


def create_mock_sensor_suite():
    """Create a complete mock sensor suite for testing"""
    return {
        'pixhawk': MockPixhawk(),
        'dvl': MockDVL(),
        'bar30': MockBar30(),
        'ins': MockINS(),
    }

