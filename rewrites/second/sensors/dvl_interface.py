"""DVL (Doppler Velocity Log) interface for Nortek Nucleus 1000"""

import time
import threading
import struct
from typing import Optional, Callable
from .sensor_data import VelocityData, SensorReading

try:
    import serial
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False
    print("Warning: pyserial not available. DVL interface will use mock mode.")


class DVLInterface:
    """Interface for Nortek Nucleus 1000 DVL"""
    
    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        baudrate: int = 115200,
        use_mock: bool = False
    ):
        """
        Initialize DVL interface
        
        Args:
            port: Serial port (e.g., "/dev/ttyUSB0" or "COM3")
            baudrate: Baud rate (typically 115200 for Nucleus 1000)
            use_mock: Use mock data instead of real connection
        """
        self.port = port
        self.baudrate = baudrate
        self.use_mock = use_mock or not SERIAL_AVAILABLE
        self.serial_conn = None
        self.running = False
        self.lock = threading.Lock()
        
        # Latest data
        self.latest_velocity: Optional[VelocityData] = None
        
        # Callbacks
        self.velocity_callback: Optional[Callable[[VelocityData], None]] = None
        
        # Threading
        self.read_thread: Optional[threading.Thread] = None
    
    def connect(self) -> bool:
        """Connect to DVL"""
        if self.use_mock:
            print("DVL: Using mock mode")
            self.running = True
            return True
        
        try:
            self.serial_conn = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=1.0,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE
            )
            
            print(f"DVL: Connected to {self.port} at {self.baudrate} baud")
            self.running = True
            self._start_read_thread()
            return True
            
        except Exception as e:
            print(f"DVL: Connection failed: {e}")
            print("DVL: Falling back to mock mode")
            self.use_mock = True
            self.running = True
            return False
    
    def disconnect(self):
        """Disconnect from DVL"""
        self.running = False
        if self.read_thread and self.read_thread.is_alive():
            self.read_thread.join(timeout=2.0)
        if self.serial_conn and self.serial_conn.is_open:
            try:
                self.serial_conn.close()
            except:
                pass
        print("DVL: Disconnected")
    
    def _start_read_thread(self):
        """Start background thread for reading DVL data"""
        if self.use_mock:
            return
        
        self.read_thread = threading.Thread(target=self._read_loop, daemon=True)
        self.read_thread.start()
    
    def _read_loop(self):
        """Background loop for reading DVL data"""
        buffer = b''
        
        while self.running:
            try:
                if self.serial_conn.in_waiting > 0:
                    data = self.serial_conn.read(self.serial_conn.in_waiting)
                    buffer += data
                    
                    # Try to parse messages from buffer
                    while len(buffer) >= 2:
                        # Look for message start (simplified - actual protocol may differ)
                        # This is a placeholder - actual Nucleus 1000 protocol parsing needed
                        if len(buffer) >= 20:  # Minimum message size
                            msg = buffer[:20]
                            buffer = buffer[20:]
                            self._parse_message(msg)
                        else:
                            break
                
                time.sleep(0.01)  # Small delay to prevent CPU spinning
                
            except Exception as e:
                if self.running:
                    print(f"DVL: Error reading data: {e}")
                break
    
    def _parse_message(self, data: bytes):
        """
        Parse DVL message
        
        Note: This is a simplified parser. Actual Nucleus 1000 protocol
        requires proper message structure parsing. This should be updated
        with actual protocol documentation.
        """
        # Placeholder parsing - actual implementation needed
        # Nucleus 1000 typically sends binary data with velocity, altitude, etc.
        try:
            # Simplified: assume first 12 bytes contain velocity (3 floats)
            if len(data) >= 12:
                vx, vy, vz = struct.unpack('<fff', data[0:12])
                
                # Get altitude if available (next 4 bytes)
                altitude = None
                if len(data) >= 16:
                    altitude = struct.unpack('<f', data[12:16])[0]
                
                timestamp = time.time()
                
                with self.lock:
                    self.latest_velocity = VelocityData(
                        timestamp=timestamp,
                        confidence=0.9,  # DVL typically has high confidence
                        vx=vx,
                        vy=vy,
                        vz=vz,
                        altitude=altitude,
                        beam_count=4  # Nucleus 1000 has 4 beams
                    )
                    if self.velocity_callback:
                        self.velocity_callback(self.latest_velocity)
        
        except Exception as e:
            print(f"DVL: Parse error: {e}")
    
    def get_velocity(self) -> Optional[VelocityData]:
        """Get latest velocity data"""
        with self.lock:
            return self.latest_velocity
    
    def set_velocity_callback(self, callback: Callable[[VelocityData], None]):
        """Set callback for velocity updates"""
        self.velocity_callback = callback
    
    def is_connected(self) -> bool:
        """Check if connected to DVL"""
        if self.use_mock:
            return True
        return self.serial_conn is not None and self.serial_conn.is_open
    
    def __enter__(self):
        """Context manager entry"""
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.disconnect()

