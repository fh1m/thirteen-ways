"""PID Controller implementation"""

import time
import numpy as np
from collections import deque
from typing import Tuple


class PIDController:
    """PID Controller with windup guard and output limits"""
    
    def __init__(
        self,
        kp=0.1,
        ki=0.01,
        kd=0.05,
        windup_guard=20.0,
        output_limits=(-1.0, 1.0)
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.previous_error = 0
        self.integral = 0
        self.last_time = time.time()
        self.windup_guard = windup_guard
        self.output_limits = output_limits
        self.errors_history = deque(maxlen=100)
        self.p_term = 0
        self.i_term = 0
        self.d_term = 0
    
    def compute(self, setpoint: float, process_variable: float) -> float:
        """Compute PID output"""
        current_time = time.time()
        delta_time = current_time - self.last_time
        if delta_time <= 0:
            delta_time = 0.001
        
        error = setpoint - process_variable
        self.errors_history.append(error)
        
        self.integral += error * delta_time
        self.integral = np.clip(self.integral, -self.windup_guard, self.windup_guard)
        
        derivative = (error - self.previous_error) / delta_time if delta_time > 0 else 0
        
        self.p_term = self.kp * error
        self.i_term = self.ki * self.integral
        self.d_term = self.kd * derivative
        
        output = self.p_term + self.i_term + self.d_term
        output = np.clip(output, self.output_limits[0], self.output_limits[1])
        
        self.previous_error = error
        self.last_time = current_time
        
        return output
    
    def reset(self):
        """Reset PID state"""
        self.previous_error = 0
        self.integral = 0
        self.last_time = time.time()
        self.errors_history.clear()
        self.p_term = 0
        self.i_term = 0
        self.d_term = 0
    
    def tune(self, kp=None, ki=None, kd=None):
        """Tune PID parameters"""
        if kp is not None:
            self.kp = kp
        if ki is not None:
            self.ki = ki
        if kd is not None:
            self.kd = kd
        self.reset()

