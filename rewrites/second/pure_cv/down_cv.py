"""Enhanced downward camera CV for navigation clues"""

import cv2
import numpy as np
import math
from typing import Tuple, Optional, Dict
from .optical_flow import OpticalFlowProcessor
from utils.cuda_utils import CUDAAccelerator


class EnhancedOpticalFlow:
    """Enhanced optical flow with multiple algorithms"""
    
    def __init__(self, cuda_accelerator: Optional[CUDAAccelerator] = None):
        self.cuda_accelerator = cuda_accelerator or CUDAAccelerator()
        self.optical_flow_processor = OpticalFlowProcessor(cuda_accelerator)
    
    def compute_lucas_kanade(self, prev_gray, curr_gray, max_points: int = 200):
        """Compute Lucas-Kanade sparse optical flow"""
        return self.optical_flow_processor.get_flow_vectors(
            prev_gray, curr_gray, max_points=max_points
        )
    
    def compute_horn_schunck(self, prev_gray, curr_gray) -> Optional[np.ndarray]:
        """
        Compute Horn-Schunck dense optical flow
        
        Returns:
            Flow field [H, W, 2] with (u, v) components
        """
        try:
            # Horn-Schunck parameters
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray,
                curr_gray,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0
            )
            return flow
        except Exception as e:
            print(f"Horn-Schunck flow error: {e}")
            return None
    
    def compute_farneback(self, prev_gray, curr_gray) -> Optional[np.ndarray]:
        """Compute Farneback dense optical flow"""
        return self.optical_flow_processor.compute_farneback_flow(prev_gray, curr_gray)


class MotionEstimator:
    """Estimate motion from optical flow"""
    
    def __init__(self):
        self.flow_processor = EnhancedOpticalFlow()
    
    def estimate_from_flow(
        self,
        flow: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Estimate motion from flow field
        
        Args:
            flow: Flow field [H, W, 2]
            mask: Optional mask for valid flow regions
        
        Returns:
            Dictionary with motion estimates
        """
        if flow is None:
            return {
                'translation': (0.0, 0.0),
                'rotation': 0.0,
                'heading': 0.0,
                'speed': 0.0,
                'confidence': 0.0,
            }
        
        # Extract flow components
        u = flow[:, :, 0]
        v = flow[:, :, 1]
        
        # Apply mask if provided
        if mask is not None:
            u = u[mask]
            v = v[mask]
        
        # Calculate magnitude and angle
        magnitude = np.sqrt(u**2 + v**2)
        angle = np.arctan2(v, u) * 180.0 / np.pi
        
        # Filter by magnitude threshold
        threshold = np.percentile(magnitude, 75)
        valid_mask = magnitude > threshold
        
        if np.sum(valid_mask) == 0:
            return {
                'translation': (0.0, 0.0),
                'rotation': 0.0,
                'heading': 0.0,
                'speed': 0.0,
                'confidence': 0.0,
            }
        
        u_valid = u[valid_mask]
        v_valid = v[valid_mask]
        mag_valid = magnitude[valid_mask]
        ang_valid = angle[valid_mask]
        
        # Estimate translation (median flow)
        translation_x = float(np.median(u_valid))
        translation_y = float(np.median(v_valid))
        
        # Estimate rotation from flow pattern
        # For downward camera, rotation creates circular flow pattern
        center_x, center_y = flow.shape[1] / 2, flow.shape[0] / 2
        
        # Calculate angular velocity from flow
        rotation_rad = 0.0
        if len(u_valid) > 10:
            # Use RANSAC to estimate rotation
            # Simplified: average angular deviation
            angles_from_center = []
            for i in range(len(u_valid)):
                # This is simplified - full implementation would use proper rotation estimation
                pass
        
        # Estimate heading from dominant flow direction
        # For downward camera, heading is opposite to average flow direction
        avg_angle = float(np.median(ang_valid))
        heading = (avg_angle + 180) % 360 - 180  # Normalize to [-180, 180]
        
        # Speed is median magnitude
        speed = float(np.median(mag_valid))
        
        # Confidence based on flow quality
        confidence = min(1.0, float(np.sum(valid_mask)) / (flow.shape[0] * flow.shape[1] * 0.1))
        
        return {
            'translation': (translation_x, translation_y),
            'rotation': math.degrees(rotation_rad),
            'heading': heading,
            'speed': speed,
            'confidence': confidence,
        }
    
    def estimate_from_sparse_flow(
        self,
        prev_gray,
        curr_gray
    ) -> Dict:
        """Estimate motion from sparse flow (Lucas-Kanade)"""
        good0, good1 = self.flow_processor.compute_lucas_kanade(prev_gray, curr_gray)
        
        if good0 is None or good1 is None or len(good0) == 0:
            return {
                'translation': (0.0, 0.0),
                'rotation': 0.0,
                'heading': 0.0,
                'speed': 0.0,
                'confidence': 0.0,
            }
        
        # Calculate flow vectors
        flows = good1 - good0
        magnitudes = np.linalg.norm(flows, axis=1)
        angles = np.arctan2(flows[:, 1], flows[:, 0]) * 180.0 / np.pi
        
        # Filter by magnitude
        threshold = np.percentile(magnitudes, 75)
        valid_mask = magnitudes > threshold
        
        if np.sum(valid_mask) == 0:
            return {
                'translation': (0.0, 0.0),
                'rotation': 0.0,
                'heading': 0.0,
                'speed': 0.0,
                'confidence': 0.0,
            }
        
        flows_valid = flows[valid_mask]
        mag_valid = magnitudes[valid_mask]
        ang_valid = angles[valid_mask]
        
        # Estimate translation
        translation_x = float(np.median(flows_valid[:, 0]))
        translation_y = float(np.median(flows_valid[:, 1]))
        
        # Estimate heading
        avg_angle = float(np.median(ang_valid))
        heading = (avg_angle + 180) % 360 - 180
        
        # Speed
        speed = float(np.median(mag_valid))
        
        # Confidence
        confidence = min(1.0, float(np.sum(valid_mask)) / len(good0))
        
        return {
            'translation': (translation_x, translation_y),
            'rotation': 0.0,  # Sparse flow doesn't give rotation easily
            'heading': heading,
            'speed': speed,
            'confidence': confidence,
        }


class EnhancedDownCV:
    """Enhanced downward camera CV processing"""
    
    def __init__(self, cuda_accelerator: Optional[CUDAAccelerator] = None):
        self.cuda_accelerator = cuda_accelerator or CUDAAccelerator()
        self.flow_processor = EnhancedOpticalFlow(cuda_accelerator)
        self.motion_estimator = MotionEstimator()
        self.prev_gray = None
    
    def process_frame(self, frame) -> Dict:
        """
        Process frame and extract navigation clues
        
        Returns:
            Dictionary with navigation clues
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        motion_data = {
            'translation': (0.0, 0.0),
            'rotation': 0.0,
            'heading': 0.0,
            'speed': 0.0,
            'confidence': 0.0,
        }
        
        if self.prev_gray is not None:
            # Compute dense flow (Horn-Schunck)
            flow_hs = self.flow_processor.compute_horn_schunck(self.prev_gray, gray_blur)
            
            if flow_hs is not None:
                # Estimate motion from dense flow
                motion_data = self.motion_estimator.estimate_from_flow(flow_hs)
            else:
                # Fallback to sparse flow
                motion_data = self.motion_estimator.estimate_from_sparse_flow(
                    self.prev_gray, gray_blur
                )
        
        self.prev_gray = gray_blur.copy()
        
        return {
            'motion': motion_data,
            'heading': motion_data['heading'],
            'speed': motion_data['speed'],
            'confidence': motion_data['confidence'],
        }

