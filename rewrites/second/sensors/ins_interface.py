"""INS (Inertial Navigation System) interface for Vectornav VN200"""

import time
import threading
import struct
from typing import Optional, Callable
from .sensor_data import AttitudeData

try:
    import serial
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False
    print("Warning: pyserial not available. INS interface will use mock mode.")


class INSInterface:
    """Interface for Vectornav VN200 INS"""
    
    def __init__(
        self,
        port: str = "/dev/ttyUSB1",
        baudrate: int = 115200,
        use_mock: bool = False
    ):
        """
        Initialize INS interface
        
        Args:
            port: Serial port (e.g., "/dev/ttyUSB1" or "COM4")
            baudrate: Baud rate (typically 115200 for VN200)
            use_mock: Use mock data instead of real connection
        """
        self.port = port
        self.baudrate = baudrate
        self.use_mock = use_mock or not SERIAL_AVAILABLE
        self.serial_conn = None
        self.running = False
        self.lock = threading.Lock()
        
        # Latest data
        self.latest_attitude: Optional[AttitudeData] = None
        
        # Callbacks
        self.attitude_callback: Optional[Callable[[AttitudeData], None]] = None
        
        # Threading
        self.read_thread: Optional[threading.Thread] = None
    
    def connect(self) -> bool:
        """Connect to INS"""
        if self.use_mock:
            print("INS: Using mock mode")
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
            
            # VN200 typically uses ASCII or binary protocol
            # Request binary output format (VNBIN command)
            # This is simplified - actual VN200 setup needed
            print(f"INS: Connected to {self.port} at {self.baudrate} baud")
            self.running = True
            self._start_read_thread()
            return True
            
        except Exception as e:
            print(f"INS: Connection failed: {e}")
            print("INS: Falling back to mock mode")
            self.use_mock = True
            self.running = True
            return False
    
    def disconnect(self):
        """Disconnect from INS"""
        self.running = False
        if self.read_thread and self.read_thread.is_alive():
            self.read_thread.join(timeout=2.0)
        if self.serial_conn and self.serial_conn.is_open:
            try:
                self.serial_conn.close()
            except:
                pass
        print("INS: Disconnected")
    
    def _start_read_thread(self):
        """Start background thread for reading INS data"""
        if self.use_mock:
            return
        
        self.read_thread = threading.Thread(target=self._read_loop, daemon=True)
        self.read_thread.start()
    
    def _read_loop(self):
        """Background loop for reading INS data"""
        buffer = b''
        
        while self.running:
            try:
                if self.serial_conn.in_waiting > 0:
                    data = self.serial_conn.read(self.serial_conn.in_waiting)
                    buffer += data
                    
                    # VN200 can output ASCII or binary
                    # Try to parse binary first (more efficient)
                    while len(buffer) >= 4:
                        # Look for sync bytes (0xFA, 0x35 for VN200 binary)
                        sync_idx = buffer.find(b'\xFA\x35')
                        if sync_idx == -1:
                            # No sync found, try ASCII parsing
                            self._parse_ascii(buffer)
                            buffer = b''
                            break
                        
                        if sync_idx > 0:
                            buffer = buffer[sync_idx:]
                        
                        # Check if we have enough data for a complete message
                        if len(buffer) >= 4:
                            # Read message length (bytes 2-3)
                            msg_len = struct.unpack('<H', buffer[2:4])[0]
                            if len(buffer) >= msg_len:
                                msg = buffer[:msg_len]
                                buffer = buffer[msg_len:]
                                self._parse_binary_message(msg)
                            else:
                                break
                        else:
                            break
                
                time.sleep(0.01)
                
            except Exception as e:
                if self.running:
                    print(f"INS: Error reading data: {e}")
                break
    
    def _parse_binary_message(self, data: bytes):
        """Parse VN200 binary message"""
        try:
            if len(data) < 4:
                return
            
            # VN200 binary message structure:
            # Sync bytes (2) + Length (2) + Message ID (1) + Data + Checksum (2)
            sync = data[0:2]
            length = struct.unpack('<H', data[2:4])[0]
            
            if sync != b'\xFA\x35' or len(data) < length:
                return
            
            # Message ID determines data type
            # Group 1 (0x01-0x0F): VNYMR, VNYBA, etc.
            # This is simplified - actual parsing needs message ID handling
            
            # Try to extract attitude if available (typically in VNYMR message)
            # Placeholder parsing - actual VN200 protocol needed
            if length >= 20:
                # Assume attitude data is present (roll, pitch, yaw as floats)
                try:
                    roll, pitch, yaw = struct.unpack('<fff', data[4:16])
                    
                    timestamp = time.time()
                    
                    with self.lock:
                        self.latest_attitude = AttitudeData(
                            timestamp=timestamp,
                            confidence=0.95,
                            roll=roll * 180.0 / 3.14159,  # Convert to degrees
                            pitch=pitch * 180.0 / 3.14159,
                            yaw=yaw * 180.0 / 3.14159,
                            source="ins"
                        )
                        if self.attitude_callback:
                            self.attitude_callback(self.latest_attitude)
                except:
                    pass
        
        except Exception as e:
            print(f"INS: Binary parse error: {e}")
    
    def _parse_ascii(self, data: bytes):
        """Parse VN200 ASCII message (VNYMR format)"""
        try:
            text = data.decode('utf-8', errors='ignore')
            lines = text.split('\n')
            
            for line in lines:
                if line.startswith('$VNYMR'):
                    # VNYMR format: $VNYMR,yaw,pitch,roll,magx,magy,magz,accelx,accely,accelz,gyrox,gyroy,gyroz
                    parts = line.split(',')
                    if len(parts) >= 4:
                        try:
                            yaw = float(parts[1])
                            pitch = float(parts[2])
                            roll = float(parts[3])
                            
                            timestamp = time.time()
                            
                            with self.lock:
                                self.latest_attitude = AttitudeData(
                                    timestamp=timestamp,
                                    confidence=0.95,
                                    roll=roll,
                                    pitch=pitch,
                                    yaw=yaw,
                                    source="ins"
                                )
                                if self.attitude_callback:
                                    self.attitude_callback(self.latest_attitude)
                        except ValueError:
                            pass
        
        except Exception as e:
            print(f"INS: ASCII parse error: {e}")
    
    def get_attitude(self) -> Optional[AttitudeData]:
        """Get latest attitude data"""
        with self.lock:
            return self.latest_attitude
    
    def set_attitude_callback(self, callback: Callable[[AttitudeData], None]):
        """Set callback for attitude updates"""
        self.attitude_callback = callback
    
    def is_connected(self) -> bool:
        """Check if connected to INS"""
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

