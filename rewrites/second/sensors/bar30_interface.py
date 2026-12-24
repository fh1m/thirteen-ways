"""Bar30 depth sensor interface (Blue Robotics)"""

import time
import threading
from typing import Optional, Callable
from .sensor_data import DepthData

try:
    import smbus2
    SMBUS_AVAILABLE = True
except ImportError:
    SMBUS_AVAILABLE = False

try:
    import serial
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False


class Bar30Interface:
    """Interface for Blue Robotics Bar30 pressure/depth sensor"""
    
    # Bar30 I2C address
    BAR30_I2C_ADDRESS = 0x76
    
    # MS5837 registers (Bar30 uses MS5837-30BA)
    MS5837_RESET = 0x1E
    MS5837_ADC_READ = 0x00
    MS5837_PROM_READ = 0xA0
    MS5837_CONVERT_D1_256 = 0x40
    MS5837_CONVERT_D2_256 = 0x50
    
    def __init__(
        self,
        i2c_bus: int = 1,
        serial_port: Optional[str] = None,
        use_mock: bool = False
    ):
        """
        Initialize Bar30 interface
        
        Args:
            i2c_bus: I2C bus number (typically 1 for Jetson)
            serial_port: Optional serial port if using serial interface
            use_mock: Use mock data instead of real connection
        """
        self.i2c_bus = i2c_bus
        self.serial_port = serial_port
        self.use_mock = use_mock
        self.bus = None
        self.serial_conn = None
        self.running = False
        self.lock = threading.Lock()
        
        # Calibration coefficients (loaded from PROM)
        self.coeffs = [0] * 8
        
        # Latest data
        self.latest_depth: Optional[DepthData] = None
        
        # Callbacks
        self.depth_callback: Optional[Callable[[DepthData], None]] = None
        
        # Threading
        self.read_thread: Optional[threading.Thread] = None
        
        # Use I2C if available, otherwise try serial
        self.use_i2c = SMBUS_AVAILABLE and serial_port is None
    
    def connect(self) -> bool:
        """Connect to Bar30 sensor"""
        if self.use_mock:
            print("Bar30: Using mock mode")
            self.running = True
            return True
        
        if self.use_i2c:
            return self._connect_i2c()
        elif self.serial_port:
            return self._connect_serial()
        else:
            print("Bar30: No connection method available, using mock mode")
            self.use_mock = True
            self.running = True
            return False
    
    def _connect_i2c(self) -> bool:
        """Connect via I2C"""
        try:
            self.bus = smbus2.SMBus(self.i2c_bus)
            
            # Reset sensor
            self.bus.write_byte(self.BAR30_I2C_ADDRESS, self.MS5837_RESET)
            time.sleep(0.01)
            
            # Read calibration coefficients from PROM
            for i in range(8):
                data = self.bus.read_i2c_block_data(
                    self.BAR30_I2C_ADDRESS,
                    self.MS5837_PROM_READ + (i * 2),
                    2
                )
                self.coeffs[i] = (data[0] << 8) | data[1]
            
            # Verify CRC (coefficient 7 contains CRC)
            crc = (self.coeffs[7] & 0xF000) >> 12
            # Simplified CRC check (full implementation needed)
            
            print(f"Bar30: Connected via I2C bus {self.i2c_bus}")
            self.running = True
            self._start_read_thread()
            return True
            
        except Exception as e:
            print(f"Bar30: I2C connection failed: {e}")
            print("Bar30: Falling back to mock mode")
            self.use_mock = True
            self.running = True
            return False
    
    def _connect_serial(self) -> bool:
        """Connect via serial (if Bar30 connected via serial adapter)"""
        try:
            self.serial_conn = serial.Serial(
                port=self.serial_port,
                baudrate=9600,
                timeout=1.0
            )
            print(f"Bar30: Connected via serial {self.serial_port}")
            self.running = True
            self._start_read_thread()
            return True
            
        except Exception as e:
            print(f"Bar30: Serial connection failed: {e}")
            print("Bar30: Falling back to mock mode")
            self.use_mock = True
            self.running = True
            return False
    
    def disconnect(self):
        """Disconnect from Bar30"""
        self.running = False
        if self.read_thread and self.read_thread.is_alive():
            self.read_thread.join(timeout=2.0)
        if self.bus:
            try:
                self.bus.close()
            except:
                pass
        if self.serial_conn and self.serial_conn.is_open:
            try:
                self.serial_conn.close()
            except:
                pass
        print("Bar30: Disconnected")
    
    def _start_read_thread(self):
        """Start background thread for reading depth data"""
        self.read_thread = threading.Thread(target=self._read_loop, daemon=True)
        self.read_thread.start()
    
    def _read_loop(self):
        """Background loop for reading depth data"""
        while self.running:
            try:
                if self.use_i2c:
                    depth_data = self._read_i2c()
                elif self.serial_conn:
                    depth_data = self._read_serial()
                else:
                    depth_data = None
                
                if depth_data:
                    with self.lock:
                        self.latest_depth = depth_data
                        if self.depth_callback:
                            self.depth_callback(depth_data)
                
                time.sleep(0.1)  # Read at ~10Hz
                
            except Exception as e:
                if self.running:
                    print(f"Bar30: Error reading data: {e}")
                time.sleep(1.0)
    
    def _read_i2c(self) -> Optional[DepthData]:
        """Read depth via I2C"""
        try:
            # Request D1 conversion (pressure)
            self.bus.write_byte(self.BAR30_I2C_ADDRESS, self.MS5837_CONVERT_D1_256)
            time.sleep(0.01)
            
            # Read ADC
            data = self.bus.read_i2c_block_data(self.BAR30_I2C_ADDRESS, self.MS5837_ADC_READ, 3)
            D1 = (data[0] << 16) | (data[1] << 8) | data[2]
            
            # Request D2 conversion (temperature)
            self.bus.write_byte(self.BAR30_I2C_ADDRESS, self.MS5837_CONVERT_D2_256)
            time.sleep(0.01)
            
            # Read ADC
            data = self.bus.read_i2c_block_data(self.BAR30_I2C_ADDRESS, self.MS5837_ADC_READ, 3)
            D2 = (data[0] << 16) | (data[1] << 8) | data[2]
            
            # Calculate pressure and temperature using MS5837 algorithm
            # (Simplified - full implementation needed)
            pressure, temperature = self._calculate_pressure_temperature(D1, D2)
            
            # Convert pressure to depth (simplified: depth = (pressure - atmospheric) / (density * g))
            # For freshwater: depth = (pressure - 101325) / (1000 * 9.81)
            atmospheric_pressure = 101325  # Pa
            water_density = 1000  # kg/m^3
            gravity = 9.81  # m/s^2
            depth = (pressure - atmospheric_pressure) / (water_density * gravity)
            
            return DepthData(
                timestamp=time.time(),
                confidence=0.95,
                depth=max(0.0, depth),  # Depth cannot be negative
                pressure=pressure,
                temperature=temperature,
                compensated=True
            )
            
        except Exception as e:
            print(f"Bar30: I2C read error: {e}")
            return None
    
    def _read_serial(self) -> Optional[DepthData]:
        """Read depth via serial"""
        try:
            if self.serial_conn.in_waiting > 0:
                line = self.serial_conn.readline().decode('utf-8').strip()
                # Parse serial output (format depends on firmware)
                # Placeholder - actual parsing needed based on firmware
                return None
        except Exception as e:
            print(f"Bar30: Serial read error: {e}")
        return None
    
    def _calculate_pressure_temperature(self, D1: int, D2: int) -> tuple:
        """
        Calculate pressure and temperature from raw ADC values
        Using MS5837-30BA algorithm
        """
        # Extract calibration coefficients
        C1 = self.coeffs[1]
        C2 = self.coeffs[2]
        C3 = self.coeffs[3]
        C4 = self.coeffs[4]
        C5 = self.coeffs[5]
        C6 = self.coeffs[6]
        
        # Calculate temperature
        dT = D2 - (C5 * 256)
        TEMP = 2000 + (dT * C6) / 8388608
        
        # Temperature compensation
        T2 = 0
        if TEMP < 2000:
            T2 = 3 * (dT ** 2) / 8589934592
            T2 = T2 + (TEMP - 2000) ** 2 * 2
        
        TEMP = TEMP - T2
        
        # Calculate pressure
        OFF = (C2 * 131072) + (C4 * dT) / 64
        SENS = (C1 * 65536) + (C3 * dT) / 128
        
        if TEMP < 2000:
            OFF2 = 61 * (TEMP - 2000) ** 2 / 16
            SENS2 = 2 * (TEMP - 2000) ** 2
            if TEMP < -1500:
                OFF2 = OFF2 + 15 * (TEMP + 1500) ** 2
                SENS2 = SENS2 + 8 * (TEMP + 1500) ** 2
            OFF = OFF - OFF2
            SENS = SENS - SENS2
        
        pressure = (D1 * SENS / 2097152 - OFF) / 32768
        temperature = TEMP / 100.0  # Convert to Celsius
        
        return pressure, temperature
    
    def get_depth(self) -> Optional[DepthData]:
        """Get latest depth data"""
        with self.lock:
            return self.latest_depth
    
    def set_depth_callback(self, callback: Callable[[DepthData], None]):
        """Set callback for depth updates"""
        self.depth_callback = callback
    
    def is_connected(self) -> bool:
        """Check if connected to Bar30"""
        if self.use_mock:
            return True
        return (self.bus is not None) or (self.serial_conn is not None and self.serial_conn.is_open)
    
    def __enter__(self):
        """Context manager entry"""
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.disconnect()

