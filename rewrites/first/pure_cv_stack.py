"""
Pure Computer Vision Stack - Optical Flow, Line Detection, Feature Tracking

This module encapsulates pure CV operations without deep learning:
- Optical flow (Lucas-Kanade, Farneback)
- Hough line detection for heading/roll
- Feature tracking and affine motion estimation
- CUDA acceleration where available
"""

import cv2
import numpy as np
import math
from typing import Optional, Tuple, List
from collections import deque


class OpticalFlowProcessor:
    """GPU-accelerated optical flow processing"""

    def __init__(self, cuda_enabled=True):
        """
        Initialize optical flow processor.
        
        Args:
            cuda_enabled: Whether to use CUDA acceleration
        """
        self.cuda_enabled = False
        self.cuda_gftt = None
        self.cuda_pyrLK = None
        self.cuda_canny = None
        
        if cuda_enabled:
            self._init_cuda()

    def _init_cuda(self):
        """Initialize CUDA accelerators if available."""
        try:
            if hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self.cuda_enabled = True
                try:
                    self.cuda_gftt = cv2.cuda.createGoodFeaturesToTrackDetector(
                        cv2.CV_8UC1,
                        maxCorners=800,
                        qualityLevel=0.01,
                        minDistance=7,
                        blockSize=7,
                    )
                except Exception:
                    self.cuda_gftt = None
                try:
                    self.cuda_pyrLK = cv2.cuda.SparsePyrLKOpticalFlow_create(
                        winSize=(21, 21), maxLevel=3, iters=30
                    )
                except Exception:
                    self.cuda_pyrLK = None
                try:
                    self.cuda_canny = cv2.cuda.createCannyEdgeDetector(
                        50, 150, apertureSize=3, L2gradient=False
                    )
                except Exception:
                    self.cuda_canny = None
        except Exception:
            self.cuda_enabled = False

    def compute_affine_from_flow(
        self, prev_gray, gray
    ) -> Tuple[float, float, float, int]:
        """
        Estimate in-plane rotation (yaw) and translation from feature flow.
        
        Args:
            prev_gray: Previous grayscale frame
            gray: Current grayscale frame
            
        Returns:
            (yaw_radians, tx, ty, num_inliers)
        """
        try:
            if (
                self.cuda_enabled
                and self.cuda_gftt is not None
                and self.cuda_pyrLK is not None
            ):
                gpu_prev = cv2.cuda_GpuMat()
                gpu_curr = cv2.cuda_GpuMat()
                gpu_prev.upload(prev_gray)
                gpu_curr.upload(gray)
                kp = self.cuda_gftt.detect(gpu_prev)
                if kp is None or len(kp) == 0:
                    return 0.0, 0.0, 0.0, 0
                p0 = cv2.cuda_GpuMat(np.float32(kp).reshape(-1, 1, 2))
                p1, st, err = self.cuda_pyrLK.calc(gpu_prev, gpu_curr, p0, None)
                p0 = p0.download()
                p1 = p1.download() if p1 is not None else None
                st = st.download() if st is not None else None
            else:
                p0 = cv2.goodFeaturesToTrack(
                    prev_gray,
                    maxCorners=500,
                    qualityLevel=0.01,
                    minDistance=7,
                    blockSize=7,
                )
                if p0 is None:
                    return 0.0, 0.0, 0.0, 0
                p1, st, err = cv2.calcOpticalFlowPyrLK(
                    prev_gray,
                    gray,
                    p0,
                    None,
                    winSize=(21, 21),
                    maxLevel=3,
                    criteria=(
                        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                        30,
                        0.01,
                    ),
                )
            if p0 is None:
                return 0.0, 0.0, 0.0, 0
            if p1 is None or st is None:
                return 0.0, 0.0, 0.0, 0
                
            good_p0 = p0[st.flatten() == 1]
            good_p1 = p1[st.flatten() == 1]
            if len(good_p0) < 10:
                return 0.0, 0.0, 0.0, 0
                
            M, inliers = cv2.estimateAffine2D(
                good_p0, good_p1, ransacReprojThreshold=3.0, confidence=0.99
            )
            if M is None:
                return 0.0, 0.0, 0.0, 0
                
            a00, a01 = M[0, 0], M[0, 1]
            yaw_rad = math.atan2(a01, a00)
            tx, ty = M[0, 2], M[1, 2]
            inl = int(inliers.sum()) if inliers is not None else len(good_p0)
            return yaw_rad, tx, ty, inl
        except Exception:
            return 0.0, 0.0, 0.0, 0

    def compute_dense_flow(self, prev_gray, gray) -> np.ndarray:
        """
        Compute dense optical flow using Farneback.
        
        Args:
            prev_gray: Previous grayscale frame
            gray: Current grayscale frame
            
        Returns:
            Flow field (H x W x 2)
        """
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        return flow


class LineAnalyzer:
    """Hough line detection for navigation cues"""

    def __init__(self, cuda_enabled=True):
        """
        Initialize line analyzer.
        
        Args:
            cuda_enabled: Whether to use CUDA for edge detection
        """
        self.cuda_enabled = False
        self.cuda_canny = None
        
        if cuda_enabled:
            try:
                if hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0:
                    self.cuda_canny = cv2.cuda.createCannyEdgeDetector(
                        50, 150, apertureSize=3, L2gradient=False
                    )
                    self.cuda_enabled = True
            except Exception:
                pass

    def detect_dominant_line_angle(self, gray) -> Tuple[Optional[float], List]:
        """
        Find dominant line orientation using Hough transform.
        
        Args:
            gray: Grayscale image
            
        Returns:
            (dominant_angle_deg, list_of_line_segments)
        """
        if self.cuda_enabled and self.cuda_canny is not None:
            gpu_img = cv2.cuda_GpuMat()
            gpu_img.upload(gray)
            gpu_edges = self.cuda_canny.detect(gpu_img)
            edges = gpu_edges.download()
        else:
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=60, minLineLength=40, maxLineGap=10
        )
        
        if lines is None:
            return None, []
            
        angles = []
        segs = []
        for l in lines:
            x1, y1, x2, y2 = l[0]
            angle = math.degrees(math.atan2((y2 - y1), (x2 - x1)))
            angles.append(angle)
            segs.append((x1, y1, x2, y2))
            
        if len(angles) == 0:
            return None, segs
            
        # Normalize angle to [-90, 90]
        angles = [((a + 90) % 180) - 90 for a in angles]
        dominant = float(np.median(angles))
        
        return dominant, segs


class FrontCameraNavigation:
    """Front camera navigation using pure CV"""

    def __init__(self):
        """Initialize front camera navigator."""
        self.prev_gray = None
        self.cumulative_heading_deg = 0.0
        self.heading_deg = None
        self.heading_confidence = 0.0
        
        self.flow_processor = OpticalFlowProcessor()
        self.line_analyzer = LineAnalyzer()

    def process_frame(self, frame) -> dict:
        """
        Process frame and extract navigation cues.
        
        Args:
            frame: Input frame (BGR)
            
        Returns:
            Dict with "yaw_delta_deg", "heading_deg", "heading_confidence", etc.
        """
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        result = {
            "yaw_delta_deg": 0.0,
            "heading_deg": self.cumulative_heading_deg,
            "heading_confidence": 0.0,
            "roll_deg": 0.0,
            "flow_speed": 0.0,
            "inliers": 0,
        }
        
        # Optical flow
        if self.prev_gray is not None:
            yaw_rad, tx, ty, inliers = self.flow_processor.compute_affine_from_flow(
                self.prev_gray, gray_blur
            )
            yaw_deg = math.degrees(yaw_rad)
            self.cumulative_heading_deg += yaw_deg
            result["yaw_delta_deg"] = yaw_deg
            result["heading_deg"] = self.cumulative_heading_deg
            result["inliers"] = inliers
        
        # Line analysis
        dom_angle, segs = self.line_analyzer.detect_dominant_line_angle(gray_blur)
        if dom_angle is not None:
            result["roll_deg"] = dom_angle
            result["heading_confidence"] = min(1.0, max(0.1, len(segs) / 100.0))
        
        self.prev_gray = gray_blur
        return result


class DownCameraNavigation:
    """Downward camera navigation using pure CV"""

    def __init__(self):
        """Initialize downward camera navigator."""
        self.prev_gray = None
        self.flow_processor = OpticalFlowProcessor()
        
        # Tracking history
        self.heading_history = deque(maxlen=50)
        self.velocity_history = deque(maxlen=50)
        self.confidence_history = deque(maxlen=50)

    def process_frame(self, frame) -> dict:
        """
        Process downward frame and extract navigation cues.
        
        Args:
            frame: Input frame (BGR)
            
        Returns:
            Dict with heading, velocity, confidence estimates
        """
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        result = {
            "heading_deg": None,
            "velocity": 0.0,
            "confidence": 0.0,
        }
        
        if self.prev_gray is not None:
            # Dense flow
            flow = self.flow_processor.compute_dense_flow(self.prev_gray, gray)
            mag = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
            ang = np.arctan2(flow[:, :, 1], flow[:, :, 0]) * 180.0 / np.pi
            
            # High-flow region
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
                
                result["heading_deg"] = heading_down
                result["velocity"] = vel
                result["confidence"] = conf
                
                self.heading_history.append(heading_down)
                self.velocity_history.append(vel)
                self.confidence_history.append(conf)
        
        self.prev_gray = gray.copy()
        return result
