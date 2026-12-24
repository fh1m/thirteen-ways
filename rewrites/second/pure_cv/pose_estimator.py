"""Pose estimation from pure CV cues"""

import cv2
import numpy as np
import math
from collections import deque
from typing import Dict, Optional
from .optical_flow import OpticalFlowProcessor
from .line_detector import LineDetector
from utils.cuda_utils import CUDAAccelerator


class PoseEstimator:
    """Estimate pose (yaw, heading, roll) from pure CV"""
    
    def __init__(self, role="front", cuda_accelerator: Optional[CUDAAccelerator] = None):
        self.role = role  # "front" or "down"
        self.cuda_accelerator = cuda_accelerator or CUDAAccelerator()
        self.optical_flow = OpticalFlowProcessor(cuda_accelerator)
        self.line_detector = LineDetector(cuda_accelerator)
        
        # State
        self.purecv_prev_gray = None
        self.prev_gray_for_down = None
        self.cumulative_heading_deg = 0.0
        
        # Histories
        self.cv_pose_history = {
            "yaw": deque(maxlen=200),
            "pitch": deque(maxlen=200),
            "roll": deque(maxlen=200),
            "heading": deque(maxlen=200),
        }
        self.flow_speed_history = deque(maxlen=200)
        self.line_angle_history = deque(maxlen=200)
        
        # Role-specific estimates
        self.heading_front_deg = None
        self.heading_front_conf = 0.0
        self.heading_history_down = deque(maxlen=50)
        self.velocity_history_down = deque(maxlen=50)
        self.confidence_history_down = deque(maxlen=50)
    
    def process_frame(self, frame, camera_hint="front") -> Dict:
        """Process frame and return pose estimates"""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Optical flow and affine rotation (yaw delta)
        yaw_deg = 0.0
        flow_speed = 0.0
        inliers = 0
        good0 = None
        good1 = None
        
        if self.purecv_prev_gray is not None:
            yaw_rad, tx, ty, inliers = self.optical_flow.compute_affine_from_flow(
                self.purecv_prev_gray, gray_blur
            )
            yaw_deg = math.degrees(yaw_rad)
            self.cumulative_heading_deg += yaw_deg
            
            # Get flow vectors for visualization
            good0, good1 = self.optical_flow.get_flow_vectors(
                self.purecv_prev_gray, gray_blur, max_points=200
            )
            
            if good0 is not None and good1 is not None:
                flows = good1 - good0
                mags = np.linalg.norm(flows, axis=1)
                if mags.size > 0:
                    flow_speed = float(np.median(mags))
        
        self.purecv_prev_gray = gray_blur
        
        # Line analysis for roll/heading cues
        dom_angle, segs = self.line_detector.analyze_lines(gray_blur)
        roll_deg = float(dom_angle) if dom_angle is not None else 0.0
        
        # Update histories
        self.cv_pose_history["yaw"].append(yaw_deg)
        self.cv_pose_history["roll"].append(roll_deg)
        self.cv_pose_history["heading"].append(self.cumulative_heading_deg)
        self.cv_pose_history["pitch"].append(0.0)  # Placeholder
        self.flow_speed_history.append(flow_speed)
        
        if dom_angle is not None:
            self.line_angle_history.append(dom_angle)
        
        # Role-specific heading estimates
        if self.role == "front":
            if dom_angle is not None:
                self.heading_front_deg = -dom_angle
                self.heading_front_conf = min(1.0, max(0.1, (len(segs) if segs else 0) / 100.0))
        else:
            # Down camera: use Farneback flow
            if self.prev_gray_for_down is not None:
                flow = self.optical_flow.compute_farneback_flow(
                    self.prev_gray_for_down, gray
                )
                mag = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
                ang = np.arctan2(flow[:, :, 1], flow[:, :, 0]) * 180.0 / np.pi
                thr = np.percentile(mag, 75)
                mask = mag > thr
                
                if np.any(mask):
                    x_comp = np.cos(np.deg2rad(ang[mask])) * mag[mask]
                    y_comp = np.sin(np.deg2rad(ang[mask])) * mag[mask]
                    avg_x = float(np.mean(x_comp))
                    avg_y = float(np.mean(y_comp))
                    heading_down = math.degrees(math.atan2(-avg_y, -avg_x))
                    vel = math.sqrt(avg_x**2 + avg_y**2)
                    conf = float(np.mean(mag[mask]) / (np.max(mag) + 1e-9))
                    
                    self.heading_history_down.append(heading_down)
                    self.velocity_history_down.append(vel)
                    self.confidence_history_down.append(conf)
            
            self.prev_gray_for_down = gray.copy()
        
        return {
            "yaw_deg": yaw_deg,
            "heading_deg": self.cumulative_heading_deg,
            "roll_deg": roll_deg,
            "flow_speed": flow_speed,
            "flow_vectors": (good0, good1),
            "line_segments": segs,
            "inliers": inliers,
        }

