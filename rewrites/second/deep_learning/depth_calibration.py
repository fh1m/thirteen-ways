"""Metric depth calibration using sensor ground truth"""

import numpy as np
from typing import Optional, Tuple, List
from collections import deque
import time


class MetricCalibrator:
    """Calibrate monocular depth to metric scale using sensor reference points"""
    
    def __init__(
        self,
        reference_distance: float = 1.0,  # Reference distance in meters
        min_samples: int = 5,
        max_age_seconds: float = 60.0,
    ):
        """
        Initialize metric calibrator
        
        Args:
            reference_distance: Known reference distance for calibration (e.g., 1m)
            min_samples: Minimum samples before calibration
            max_age_seconds: Maximum age of calibration before recalibration
        """
        self.reference_distance = reference_distance
        self.min_samples = min_samples
        self.max_age_seconds = max_age_seconds
        
        # Calibration data: (mono_depth, sensor_depth, timestamp)
        self.calibration_samples: deque = deque(maxlen=100)
        
        # Current calibration
        self.scale_factor: Optional[float] = None
        self.scale_factor_confidence: float = 0.0
        self.last_calibration_time: Optional[float] = None
    
    def add_calibration_point(
        self,
        mono_depth: float,
        sensor_depth: float,
        confidence: float = 1.0
    ) -> bool:
        """
        Add a calibration point
        
        Args:
            mono_depth: Monocular depth estimate (relative)
            sensor_depth: Sensor depth measurement (metric)
            confidence: Confidence in this calibration point
        
        Returns:
            True if calibration updated
        """
        if mono_depth <= 0 or sensor_depth <= 0:
            return False
        
        timestamp = time.time()
        self.calibration_samples.append({
            'mono_depth': mono_depth,
            'sensor_depth': sensor_depth,
            'confidence': confidence,
            'timestamp': timestamp,
        })
        
        # Recalibrate if we have enough samples
        if len(self.calibration_samples) >= self.min_samples:
            return self._recalibrate()
        
        return False
    
    def _recalibrate(self) -> bool:
        """Recalculate scale factor from calibration samples"""
        if len(self.calibration_samples) < self.min_samples:
            return False
        
        # Filter recent samples
        current_time = time.time()
        recent_samples = [
            s for s in self.calibration_samples
            if current_time - s['timestamp'] < self.max_age_seconds
        ]
        
        if len(recent_samples) < self.min_samples:
            return False
        
        # Calculate scale factors for each sample
        scale_factors = []
        weights = []
        
        for sample in recent_samples:
            if sample['mono_depth'] > 0:
                scale = sample['sensor_depth'] / sample['mono_depth']
                scale_factors.append(scale)
                weights.append(sample['confidence'])
        
        if len(scale_factors) == 0:
            return False
        
        # Weighted median for robustness
        scale_factors = np.array(scale_factors)
        weights = np.array(weights)
        
        # Sort by scale factor
        sorted_indices = np.argsort(scale_factors)
        sorted_scales = scale_factors[sorted_indices]
        sorted_weights = weights[sorted_indices]
        
        # Calculate weighted median
        cumsum_weights = np.cumsum(sorted_weights)
        total_weight = cumsum_weights[-1]
        median_idx = np.searchsorted(cumsum_weights, total_weight / 2.0)
        
        self.scale_factor = float(sorted_scales[median_idx])
        
        # Calculate confidence based on consistency
        if len(scale_factors) > 1:
            std_dev = np.std(scale_factors)
            mean_scale = np.mean(scale_factors)
            cv = std_dev / (mean_scale + 1e-8)  # Coefficient of variation
            self.scale_factor_confidence = max(0.0, min(1.0, 1.0 - cv))
        else:
            self.scale_factor_confidence = 0.5
        
        self.last_calibration_time = current_time
        return True
    
    def calibrate_depth(self, mono_depth: float) -> Optional[float]:
        """
        Convert relative depth to metric depth
        
        Args:
            mono_depth: Monocular depth estimate (relative)
        
        Returns:
            Metric depth in meters, or None if not calibrated
        """
        if self.scale_factor is None or mono_depth <= 0:
            return None
        
        metric_depth = mono_depth * self.scale_factor
        return max(0.0, metric_depth)
    
    def is_calibrated(self) -> bool:
        """Check if calibrator is calibrated"""
        return self.scale_factor is not None
    
    def get_scale_factor(self) -> Optional[float]:
        """Get current scale factor"""
        return self.scale_factor
    
    def reset(self):
        """Reset calibration"""
        self.calibration_samples.clear()
        self.scale_factor = None
        self.scale_factor_confidence = 0.0
        self.last_calibration_time = None


class DepthRefiner:
    """Refine depth estimates using multiple sensor sources"""
    
    def __init__(
        self,
        bar30_weight: float = 0.4,
        dvl_weight: float = 0.3,
        mono_weight: float = 0.3,
    ):
        """
        Initialize depth refiner
        
        Args:
            bar30_weight: Weight for Bar30 depth sensor
            dvl_weight: Weight for DVL altitude
            mono_weight: Weight for monocular depth
        """
        self.bar30_weight = bar30_weight
        self.dvl_weight = dvl_weight
        self.mono_weight = mono_weight
        
        # Normalize weights
        total = bar30_weight + dvl_weight + mono_weight
        self.bar30_weight /= total
        self.dvl_weight /= total
        self.mono_weight /= total
    
    def refine_depth(
        self,
        mono_depth: Optional[float],
        bar30_depth: Optional[float],
        dvl_altitude: Optional[float],
        confidences: Optional[dict] = None
    ) -> Tuple[Optional[float], float]:
        """
        Refine depth using multiple sources
        
        Args:
            mono_depth: Monocular depth estimate
            bar30_depth: Bar30 depth measurement
            dvl_altitude: DVL altitude from bottom
            confidences: Optional dict with confidence scores
        
        Returns:
            (refined_depth, confidence)
        """
        if confidences is None:
            confidences = {
                'mono': 0.8 if mono_depth else 0.0,
                'bar30': 0.95 if bar30_depth else 0.0,
                'dvl': 0.9 if dvl_altitude else 0.0,
            }
        
        # Adjust weights based on availability and confidence
        weights = {
            'mono': self.mono_weight * confidences['mono'],
            'bar30': self.bar30_weight * confidences['bar30'],
            'dvl': self.dvl_weight * confidences['dvl'],
        }
        
        # Normalize weights
        total_weight = sum(weights.values())
        if total_weight == 0:
            return None, 0.0
        
        for key in weights:
            weights[key] /= total_weight
        
        # Weighted average
        refined_depth = 0.0
        total_confidence = 0.0
        
        if mono_depth and weights['mono'] > 0:
            refined_depth += mono_depth * weights['mono']
            total_confidence += weights['mono'] * confidences['mono']
        
        if bar30_depth and weights['bar30'] > 0:
            refined_depth += bar30_depth * weights['bar30']
            total_confidence += weights['bar30'] * confidences['bar30']
        
        if dvl_altitude and weights['dvl'] > 0:
            # DVL altitude is from bottom, need to convert to depth if we have surface reference
            # For now, use as-is (assuming we know surface depth)
            refined_depth += dvl_altitude * weights['dvl']
            total_confidence += weights['dvl'] * confidences['dvl']
        
        return refined_depth, total_confidence

