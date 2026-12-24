"""
Sensor Data Acquisition Layer - Hardware Interfaces

This module handles:
- Camera capture (single/dual cameras)
- Pixhawk communication (MAVLink)
- DVL (Doppler Velocity Log) interface
- Sensor data parsing and validation
"""

import cv2
import numpy as np
from typing import Optional, Tuple
from abc import ABC, abstractmethod


class CameraInterface:
    """Unified camera interface for multiple sources"""

    def __init__(self, source: int | str, role: str = "front"):
        """
        Initialize camera interface.
        
        Args:
            source: Camera ID (0, 1...) or video file path
            role: "front" or "down" for multi-camera setups
        """
        self.source = source
        self.role = role
        self.cap = cv2.VideoCapture(source)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera source: {source}")
        
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 30
        self.frame_count = 0

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read next frame.
        
        Returns:
            (success, frame)
        """
        ret, frame = self.cap.read()
        if ret:
            self.frame_count += 1
        return ret, frame

    def set_property(self, prop_id: int, value: float):
        """Set camera property."""
        self.cap.set(prop_id, value)

    def get_property(self, prop_id: int) -> float:
        """Get camera property."""
        return self.cap.get(prop_id)

    def release(self):
        """Release camera resources."""
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


class PixhawkInterface(ABC):
    """Abstract base for Pixhawk MAVLink communication"""

    @abstractmethod
    def connect(self, connection_string: str) -> bool:
        """Connect to Pixhawk."""
        pass

    @abstractmethod
    def disconnect(self):
        """Disconnect from Pixhawk."""
        pass

    @abstractmethod
    def get_attitude(self) -> Optional[Tuple[float, float, float]]:
        """
        Get attitude (roll, pitch, yaw in degrees).
        
        Returns:
            (roll_deg, pitch_deg, yaw_deg) or None if not available
        """
        pass

    @abstractmethod
    def get_position(self) -> Optional[Tuple[float, float, float]]:
        """
        Get position (lat, lon, alt).
        
        Returns:
            (latitude, longitude, altitude) or None if not available
        """
        pass

    @abstractmethod
    def get_velocity(self) -> Optional[Tuple[float, float, float]]:
        """
        Get velocity (vx, vy, vz in m/s).
        
        Returns:
            (vx, vy, vz) or None if not available
        """
        pass

    @abstractmethod
    def set_mode(self, mode: str) -> bool:
        """Set flight mode."""
        pass

    @abstractmethod
    def arm(self) -> bool:
        """Arm the vehicle."""
        pass

    @abstractmethod
    def disarm(self) -> bool:
        """Disarm the vehicle."""
        pass

    @abstractmethod
    def send_rc_commands(self, channels: list) -> bool:
        """
        Send RC commands.
        
        Args:
            channels: List of 8 PWM values (1000-2000)
        """
        pass


class PixhawkMockInterface(PixhawkInterface):
    """Mock Pixhawk interface for testing without hardware"""

    def __init__(self):
        """Initialize mock Pixhawk."""
        self.connected = False
        self.attitude = (0.0, 0.0, 0.0)
        self.position = (0.0, 0.0, 0.0)
        self.velocity = (0.0, 0.0, 0.0)
        self.mode = "STABILIZE"
        self.armed = False

    def connect(self, connection_string: str) -> bool:
        """Mock connection."""
        print(f"[Mock] Connecting to {connection_string}")
        self.connected = True
        return True

    def disconnect(self):
        """Mock disconnection."""
        print("[Mock] Disconnecting")
        self.connected = False

    def get_attitude(self) -> Optional[Tuple[float, float, float]]:
        """Return mock attitude."""
        if not self.connected:
            return None
        return self.attitude

    def get_position(self) -> Optional[Tuple[float, float, float]]:
        """Return mock position."""
        if not self.connected:
            return None
        return self.position

    def get_velocity(self) -> Optional[Tuple[float, float, float]]:
        """Return mock velocity."""
        if not self.connected:
            return None
        return self.velocity

    def set_mode(self, mode: str) -> bool:
        """Set mock mode."""
        if not self.connected:
            return False
        self.mode = mode
        print(f"[Mock] Mode set to {mode}")
        return True

    def arm(self) -> bool:
        """Mock arm."""
        if not self.connected:
            return False
        self.armed = True
        print("[Mock] Armed")
        return True

    def disarm(self) -> bool:
        """Mock disarm."""
        if not self.connected:
            return False
        self.armed = False
        print("[Mock] Disarmed")
        return True

    def send_rc_commands(self, channels: list) -> bool:
        """Mock RC commands."""
        if not self.connected or not self.armed:
            return False
        return True

    def update_state(self, roll: float, pitch: float, yaw: float):
        """Update mock state for testing."""
        self.attitude = (roll, pitch, yaw)


class DVLInterface(ABC):
    """Abstract base for DVL communication"""

    @abstractmethod
    def connect(self, connection_string: str) -> bool:
        """Connect to DVL."""
        pass

    @abstractmethod
    def disconnect(self):
        """Disconnect from DVL."""
        pass

    @abstractmethod
    def get_velocity(self) -> Optional[Tuple[float, float, float]]:
        """
        Get velocity (vx, vy, vz in m/s).
        
        Returns:
            (vx, vy, vz) or None if not available
        """
        pass

    @abstractmethod
    def get_altitude(self) -> Optional[float]:
        """Get altitude from bottom tracking."""
        pass

    @abstractmethod
    def is_bottom_tracking(self) -> bool:
        """Check if DVL is tracking bottom."""
        pass


class DVLMockInterface(DVLInterface):
    """Mock DVL interface for testing"""

    def __init__(self):
        """Initialize mock DVL."""
        self.connected = False
        self.velocity = (0.0, 0.0, 0.0)
        self.altitude = 100.0
        self.tracking = False

    def connect(self, connection_string: str) -> bool:
        """Mock connection."""
        print(f"[Mock] DVL connecting to {connection_string}")
        self.connected = True
        self.tracking = True
        return True

    def disconnect(self):
        """Mock disconnection."""
        print("[Mock] DVL disconnecting")
        self.connected = False
        self.tracking = False

    def get_velocity(self) -> Optional[Tuple[float, float, float]]:
        """Return mock velocity."""
        if not self.connected:
            return None
        return self.velocity

    def get_altitude(self) -> Optional[float]:
        """Return mock altitude."""
        if not self.connected or not self.tracking:
            return None
        return self.altitude

    def is_bottom_tracking(self) -> bool:
        """Return mock tracking status."""
        return self.connected and self.tracking

    def update_velocity(self, vx: float, vy: float, vz: float):
        """Update mock velocity for testing."""
        self.velocity = (vx, vy, vz)

    def update_altitude(self, alt: float):
        """Update mock altitude for testing."""
        self.altitude = alt


class SensorDataAggregator:
    """Aggregate data from multiple sensors"""

    def __init__(self):
        """Initialize aggregator."""
        self.cameras = {}
        self.pixhawk: Optional[PixhawkInterface] = None
        self.dvl: Optional[DVLInterface] = None
        self.last_frame = {}
        self.frame_timestamps = {}

    def add_camera(self, name: str, source: int | str, role: str = "front"):
        """
        Add camera to system.
        
        Args:
            name: Camera identifier
            source: Camera source (ID or path)
            role: "front" or "down"
        """
        try:
            self.cameras[name] = CameraInterface(source, role)
            print(f"✓ Camera '{name}' added ({self.cameras[name].width}x{self.cameras[name].height} @ {self.cameras[name].fps}fps)")
        except Exception as e:
            print(f"✗ Failed to add camera '{name}': {e}")

    def set_pixhawk(self, pixhawk: PixhawkInterface):
        """Set Pixhawk interface."""
        self.pixhawk = pixhawk

    def set_dvl(self, dvl: DVLInterface):
        """Set DVL interface."""
        self.dvl = dvl

    def get_camera_frame(self, camera_name: str) -> Optional[np.ndarray]:
        """Get latest frame from camera."""
        if camera_name not in self.cameras:
            return None
        ret, frame = self.cameras[camera_name].read()
        if ret:
            self.last_frame[camera_name] = frame
        return self.last_frame.get(camera_name)

    def get_all_frames(self) -> dict:
        """Get latest frames from all cameras."""
        frames = {}
        for name in self.cameras:
            frame = self.get_camera_frame(name)
            if frame is not None:
                frames[name] = frame
        return frames

    def get_sensor_data(self) -> dict:
        """Get aggregated sensor data."""
        data = {
            "timestamp": None,
            "cameras": self.get_all_frames(),
            "pixhawk": None,
            "dvl": None,
        }

        if self.pixhawk:
            data["pixhawk"] = {
                "attitude": self.pixhawk.get_attitude(),
                "position": self.pixhawk.get_position(),
                "velocity": self.pixhawk.get_velocity(),
            }

        if self.dvl:
            data["dvl"] = {
                "velocity": self.dvl.get_velocity(),
                "altitude": self.dvl.get_altitude(),
                "bottom_tracking": self.dvl.is_bottom_tracking(),
            }

        return data

    def cleanup(self):
        """Release all resources."""
        for camera in self.cameras.values():
            camera.release()
        if self.pixhawk:
            self.pixhawk.disconnect()
        if self.dvl:
            self.dvl.disconnect()
