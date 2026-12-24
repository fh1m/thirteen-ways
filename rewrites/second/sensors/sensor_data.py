"""Sensor data structures with timestamp synchronization"""

import time
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class SensorReading:
    """Base class for all sensor readings"""
    timestamp: float  # Unix timestamp in seconds (nanosecond precision via time.time_ns())
    confidence: float  # 0.0 to 1.0
    valid: bool = True
    quality: float = 1.0  # Data quality indicator (0.0 to 1.0)
    
    def __post_init__(self):
        """Validate data after initialization"""
        self.confidence = max(0.0, min(1.0, self.confidence))
        self.quality = max(0.0, min(1.0, self.quality))


@dataclass
class AttitudeData(SensorReading):
    """Attitude data (roll, pitch, yaw)"""
    roll: float = 0.0  # Roll angle in degrees
    pitch: float = 0.0  # Pitch angle in degrees
    yaw: float = 0.0  # Yaw angle in degrees
    roll_rate: Optional[float] = None  # Roll rate in deg/s
    pitch_rate: Optional[float] = None  # Pitch rate in deg/s
    yaw_rate: Optional[float] = None  # Yaw rate in deg/s
    uncertainty_roll: Optional[float] = None  # Uncertainty in degrees
    uncertainty_pitch: Optional[float] = None
    uncertainty_yaw: Optional[float] = None
    source: str = "unknown"  # "ins", "pixhawk", etc.
    
    def __post_init__(self):
        """Validate attitude data"""
        super().__post_init__()
    
    def to_radians(self):
        """Convert angles to radians"""
        return np.radians(self.roll), np.radians(self.pitch), np.radians(self.yaw)


@dataclass
class VelocityData(SensorReading):
    """Velocity data from DVL"""
    vx: float = 0.0  # X velocity in m/s
    vy: float = 0.0  # Y velocity in m/s
    vz: float = 0.0  # Z velocity in m/s
    altitude: Optional[float] = None  # Altitude from bottom in meters
    quality_vx: Optional[float] = None  # Quality indicator for vx
    quality_vy: Optional[float] = None
    quality_vz: Optional[float] = None
    beam_count: Optional[int] = None  # Number of valid DVL beams
    
    def speed(self) -> float:
        """Calculate total speed"""
        return np.sqrt(self.vx**2 + self.vy**2 + self.vz**2)
    
    def horizontal_speed(self) -> float:
        """Calculate horizontal speed"""
        return np.sqrt(self.vx**2 + self.vy**2)


@dataclass
class DepthData(SensorReading):
    """Depth data from pressure sensor"""
    depth: float = 0.0  # Depth in meters
    pressure: Optional[float] = None  # Pressure in Pa or bar
    temperature: Optional[float] = None  # Temperature in Celsius
    compensated: bool = True  # Whether temperature compensation applied
    
    def __post_init__(self):
        """Validate depth data"""
        super().__post_init__()
        if self.depth < 0:
            self.valid = False


@dataclass
class PositionData(SensorReading):
    """Position data (if GPS or other positioning available)"""
    x: float = 0.0  # X position in meters (or lat if GPS)
    y: float = 0.0  # Y position in meters (or lon if GPS)
    z: Optional[float] = None  # Z position in meters (or altitude if GPS)
    uncertainty_x: Optional[float] = None  # Position uncertainty in meters
    uncertainty_y: Optional[float] = None
    uncertainty_z: Optional[float] = None
    coordinate_system: str = "local"  # "local", "gps", "utm", etc.
    
    def distance_to(self, other: 'PositionData') -> float:
        """Calculate distance to another position"""
        dx = self.x - other.x
        dy = self.y - other.y
        dz = (self.z or 0) - (other.z or 0)
        return np.sqrt(dx**2 + dy**2 + dz**2)


class TimestampSynchronizer:
    """Synchronize timestamps across multiple sensors"""
    
    def __init__(self, max_drift_ms: float = 10.0):
        """
        Initialize timestamp synchronizer
        
        Args:
            max_drift_ms: Maximum allowed drift between sensors in milliseconds
        """
        self.max_drift_ns = max_drift_ms * 1e6  # Convert to nanoseconds
        self.sensor_offsets = {}  # Sensor name -> offset in nanoseconds
        self.reference_time = None
    
    def set_reference(self, sensor_name: str, timestamp: float):
        """Set reference sensor and timestamp"""
        self.reference_time = timestamp
        self.sensor_offsets[sensor_name] = 0.0
    
    def synchronize(self, sensor_name: str, timestamp: float) -> float:
        """
        Synchronize a sensor timestamp to reference
        
        Args:
            sensor_name: Name of the sensor
            timestamp: Raw timestamp from sensor
            
        Returns:
            Synchronized timestamp
        """
        if self.reference_time is None:
            # First sensor becomes reference
            self.set_reference(sensor_name, timestamp)
            return timestamp
        
        if sensor_name not in self.sensor_offsets:
            # Calculate offset for new sensor
            offset = timestamp - self.reference_time
            if abs(offset) > self.max_drift_ns:
                # Drift too large, reset reference
                self.set_reference(sensor_name, timestamp)
                return timestamp
            self.sensor_offsets[sensor_name] = offset
        
        return timestamp - self.sensor_offsets[sensor_name]
    
    def reset(self):
        """Reset synchronization"""
        self.sensor_offsets.clear()
        self.reference_time = None

