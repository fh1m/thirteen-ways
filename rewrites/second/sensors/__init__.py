"""Sensor integration layer for AUV navigation system"""

from .sensor_data import (
    SensorReading,
    AttitudeData,
    VelocityData,
    DepthData,
    PositionData,
)
from .pixhawk_interface import PixhawkInterface
from .dvl_interface import DVLInterface
from .bar30_interface import Bar30Interface
from .ins_interface import INSInterface

__all__ = [
    'SensorReading',
    'AttitudeData',
    'VelocityData',
    'DepthData',
    'PositionData',
    'PixhawkInterface',
    'DVLInterface',
    'Bar30Interface',
    'INSInterface',
]

