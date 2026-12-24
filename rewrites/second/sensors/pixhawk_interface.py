"""Pixhawk interface using MAVLink protocol"""

import time
import threading
from typing import Optional, Callable
from .sensor_data import AttitudeData, PositionData, VelocityData, SensorReading


try:
    from pymavlink import mavutil
    PYMAVLINK_AVAILABLE = True
except ImportError:
    PYMAVLINK_AVAILABLE = False
    print("Warning: pymavlink not available. Pixhawk interface will use mock mode.")


class PixhawkInterface:
    """Interface for Pixhawk flight controller via MAVLink"""
    
    def __init__(
        self,
        connection_string: str = "udp:127.0.0.1:14550",
        baudrate: int = 57600,
        use_mock: bool = False
    ):
        """
        Initialize Pixhawk interface
        
        Args:
            connection_string: MAVLink connection string (e.g., "udp:127.0.0.1:14550", "/dev/ttyUSB0")
            baudrate: Baud rate for serial connections
            use_mock: Use mock data instead of real connection
        """
        self.connection_string = connection_string
        self.baudrate = baudrate
        self.use_mock = use_mock or not PYMAVLINK_AVAILABLE
        self.connection = None
        self.running = False
        self.lock = threading.Lock()
        
        # Latest data
        self.latest_attitude: Optional[AttitudeData] = None
        self.latest_position: Optional[PositionData] = None
        self.latest_velocity: Optional[VelocityData] = None
        
        # Callbacks
        self.attitude_callback: Optional[Callable[[AttitudeData], None]] = None
        self.position_callback: Optional[Callable[[PositionData], None]] = None
        self.velocity_callback: Optional[Callable[[VelocityData], None]] = None
        
        # Threading
        self.read_thread: Optional[threading.Thread] = None
    
    def connect(self) -> bool:
        """Connect to Pixhawk"""
        if self.use_mock:
            print("Pixhawk: Using mock mode")
            self.running = True
            return True
        
        try:
            if 'udp' in self.connection_string or 'tcp' in self.connection_string:
                self.connection = mavutil.mavlink_connection(self.connection_string)
            else:
                self.connection = mavutil.mavlink_connection(
                    self.connection_string, baud=self.baudrate
                )
            
            # Wait for heartbeat
            print("Pixhawk: Waiting for heartbeat...")
            self.connection.wait_heartbeat(timeout=5)
            print(f"Pixhawk: Connected (system {self.connection.target_system}, component {self.connection.target_component})")
            
            self.running = True
            self._start_read_thread()
            return True
            
        except Exception as e:
            print(f"Pixhawk: Connection failed: {e}")
            print("Pixhawk: Falling back to mock mode")
            self.use_mock = True
            self.running = True
            return False
    
    def disconnect(self):
        """Disconnect from Pixhawk"""
        self.running = False
        if self.read_thread and self.read_thread.is_alive():
            self.read_thread.join(timeout=2.0)
        if self.connection:
            try:
                self.connection.close()
            except:
                pass
        print("Pixhawk: Disconnected")
    
    def _start_read_thread(self):
        """Start background thread for reading MAVLink messages"""
        if self.use_mock:
            return
        
        self.read_thread = threading.Thread(target=self._read_loop, daemon=True)
        self.read_thread.start()
    
    def _read_loop(self):
        """Background loop for reading MAVLink messages"""
        while self.running:
            try:
                msg = self.connection.recv_match(timeout=0.1)
                if msg is None:
                    continue
                
                self._process_message(msg)
                
            except Exception as e:
                if self.running:
                    print(f"Pixhawk: Error reading message: {e}")
                break
    
    def _process_message(self, msg):
        """Process incoming MAVLink message"""
        msg_type = msg.get_type()
        timestamp = time.time()
        
        if msg_type == 'ATTITUDE':
            with self.lock:
                self.latest_attitude = AttitudeData(
                    timestamp=timestamp,
                    confidence=1.0,
                    roll=msg.roll * 180.0 / 3.14159,  # Convert to degrees
                    pitch=msg.pitch * 180.0 / 3.14159,
                    yaw=msg.yaw * 180.0 / 3.14159,
                    roll_rate=msg.rollspeed * 180.0 / 3.14159,
                    pitch_rate=msg.pitchspeed * 180.0 / 3.14159,
                    yaw_rate=msg.yawspeed * 180.0 / 3.14159,
                    source="pixhawk"
                )
                if self.attitude_callback:
                    self.attitude_callback(self.latest_attitude)
        
        elif msg_type == 'GLOBAL_POSITION_INT':
            with self.lock:
                # Position in degrees * 1e7
                lat = msg.lat / 1e7
                lon = msg.lon / 1e7
                alt = msg.alt / 1000.0  # Convert mm to meters
                relative_alt = msg.relative_alt / 1000.0
                
                self.latest_position = PositionData(
                    timestamp=timestamp,
                    confidence=1.0,
                    x=lat,  # Using lat/lon as x/y for now
                    y=lon,
                    z=relative_alt,
                    coordinate_system="gps"
                )
                if self.position_callback:
                    self.position_callback(self.latest_position)
        
        elif msg_type == 'LOCAL_POSITION_NED':
            with self.lock:
                self.latest_position = PositionData(
                    timestamp=timestamp,
                    confidence=1.0,
                    x=msg.x,
                    y=msg.y,
                    z=msg.z,
                    coordinate_system="local"
                )
                if self.position_callback:
                    self.position_callback(self.latest_position)
        
        elif msg_type == 'VISION_SPEED_ESTIMATE' or msg_type == 'LOCAL_POSITION_NED':
            # Try to get velocity from available messages
            if hasattr(msg, 'vx') and hasattr(msg, 'vy') and hasattr(msg, 'vz'):
                with self.lock:
                    self.latest_velocity = VelocityData(
                        timestamp=timestamp,
                        confidence=1.0,
                        vx=msg.vx,
                        vy=msg.vy,
                        vz=msg.vz,
                        source="pixhawk"
                    )
                    if self.velocity_callback:
                        self.velocity_callback(self.latest_velocity)
    
    def get_attitude(self) -> Optional[AttitudeData]:
        """Get latest attitude data"""
        with self.lock:
            return self.latest_attitude
    
    def get_position(self) -> Optional[PositionData]:
        """Get latest position data"""
        with self.lock:
            return self.latest_position
    
    def get_velocity(self) -> Optional[VelocityData]:
        """Get latest velocity data"""
        with self.lock:
            return self.latest_velocity
    
    def set_attitude_callback(self, callback: Callable[[AttitudeData], None]):
        """Set callback for attitude updates"""
        self.attitude_callback = callback
    
    def set_position_callback(self, callback: Callable[[PositionData], None]):
        """Set callback for position updates"""
        self.position_callback = callback
    
    def set_velocity_callback(self, callback: Callable[[VelocityData], None]):
        """Set callback for velocity updates"""
        self.velocity_callback = callback
    
    def is_connected(self) -> bool:
        """Check if connected to Pixhawk"""
        if self.use_mock:
            return True
        return self.connection is not None and self.running
    
    def __enter__(self):
        """Context manager entry"""
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.disconnect()

