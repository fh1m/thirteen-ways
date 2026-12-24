"""Enhanced front camera CV for navigation clues"""

import cv2
import numpy as np
import math
from typing import List, Tuple, Optional, Dict
from .line_detector import LineDetector
from utils.cuda_utils import CUDAAccelerator


class TaskPropDetector:
    """Task-specific prop detection for ROBOSUB"""
    
    def __init__(self, cuda_accelerator: Optional[CUDAAccelerator] = None):
        self.cuda_accelerator = cuda_accelerator or CUDAAccelerator()
    
    def detect_by_color(
        self,
        frame,
        color_range: Tuple[Tuple[int, int, int], Tuple[int, int, int]],
        min_area: int = 100,
    ) -> List[Dict]:
        """
        Detect objects by color using HSV
        
        Args:
            frame: Input frame (BGR)
            color_range: ((H_min, S_min, V_min), (H_max, S_max, V_max))
            min_area: Minimum contour area
        
        Returns:
            List of detections with 'bbox', 'center', 'area', 'color'
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create mask
        lower, upper = color_range
        mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        
        # Morphological operations to clean up
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            
            # Bounding box
            x, y, w, h = cv2.boundingRect(contour)
            bbox = [x, y, x + w, y + h]
            
            # Center
            M = cv2.moments(contour)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx = x + w // 2
                cy = y + h // 2
            
            detections.append({
                'bbox': bbox,
                'center': (cx, cy),
                'area': area,
                'color': 'detected',
            })
        
        return detections
    
    def detect_buoy(self, frame) -> List[Dict]:
        """Detect buoys (typically colored cylinders)"""
        # Yellow buoy
        yellow_detections = self.detect_by_color(
            frame,
            ((20, 100, 100), (30, 255, 255)),  # Yellow in HSV
            min_area=500
        )
        
        # Red buoy
        red_detections = self.detect_by_color(
            frame,
            ((0, 100, 100), (10, 255, 255)),  # Red in HSV
            min_area=500
        )
        
        # Green buoy
        green_detections = self.detect_by_color(
            frame,
            ((50, 100, 100), (70, 255, 255)),  # Green in HSV
            min_area=500
        )
        
        all_detections = []
        for det in yellow_detections:
            det['class'] = 'yellow_buoy'
            all_detections.append(det)
        for det in red_detections:
            det['class'] = 'red_buoy'
            all_detections.append(det)
        for det in green_detections:
            det['class'] = 'green_buoy'
            all_detections.append(det)
        
        return all_detections
    
    def detect_gate(self, frame) -> List[Dict]:
        """Detect gate (typically rectangular frame)"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        for contour in contours:
            # Approximate polygon
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Check if rectangular (4 vertices)
            if len(approx) == 4:
                area = cv2.contourArea(contour)
                if area > 1000:  # Minimum gate area
                    x, y, w, h = cv2.boundingRect(contour)
                    detections.append({
                        'bbox': [x, y, x + w, y + h],
                        'center': (x + w // 2, y + h // 2),
                        'area': area,
                        'class': 'gate',
                        'vertices': approx.reshape(-1, 2).tolist(),
                    })
        
        return detections


class VanishingPointDetector:
    """Detect vanishing point from lines"""
    
    def __init__(self):
        self.line_detector = LineDetector()
    
    def detect(self, frame) -> Optional[Tuple[float, float]]:
        """
        Detect vanishing point
        
        Args:
            frame: Input frame
        
        Returns:
            (x, y) coordinates of vanishing point, or None
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, line_segments = self.line_detector.analyze_lines(gray)
        
        if len(line_segments) < 2:
            return None
        
        # Find intersection of parallel lines
        # Group lines by angle
        angles = []
        for seg in line_segments:
            x1, y1, x2, y2 = seg
            angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
            angles.append((angle, seg))
        
        # Find parallel line groups (similar angles)
        parallel_groups = []
        used = set()
        
        for i, (angle1, seg1) in enumerate(angles):
            if i in used:
                continue
            
            group = [seg1]
            used.add(i)
            
            for j, (angle2, seg2) in enumerate(angles):
                if j in used:
                    continue
                
                angle_diff = abs(angle1 - angle2)
                if angle_diff < 10 or angle_diff > 170:  # Parallel or anti-parallel
                    group.append(seg2)
                    used.add(j)
            
            if len(group) >= 2:
                parallel_groups.append(group)
        
        if len(parallel_groups) < 2:
            return None
        
        # Find intersections between groups
        intersections = []
        for i, group1 in enumerate(parallel_groups):
            for group2 in parallel_groups[i+1:]:
                for seg1 in group1:
                    for seg2 in group2:
                        intersection = self._line_intersection(seg1, seg2)
                        if intersection:
                            intersections.append(intersection)
        
        if len(intersections) == 0:
            return None
        
        # Vanishing point is the median of intersections
        intersections = np.array(intersections)
        vp_x = float(np.median(intersections[:, 0]))
        vp_y = float(np.median(intersections[:, 1]))
        
        return (vp_x, vp_y)
    
    def _line_intersection(self, seg1: Tuple, seg2: Tuple) -> Optional[Tuple[float, float]]:
        """Find intersection of two line segments"""
        x1, y1, x2, y2 = seg1
        x3, y3, x4, y4 = seg2
        
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denom) < 1e-6:
            return None
        
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        
        x = x1 + t * (x2 - x1)
        y = y1 + t * (y2 - y1)
        
        return (x, y)
    
    def get_heading_from_vp(self, vp: Tuple[float, float], frame_width: int) -> float:
        """
        Estimate heading from vanishing point
        
        Args:
            vp: Vanishing point coordinates
            frame_width: Frame width
        
        Returns:
            Heading angle in degrees (0 = center, positive = right)
        """
        vp_x, vp_y = vp
        center_x = frame_width / 2.0
        
        # Heading is deviation from center
        offset = vp_x - center_x
        # Convert to angle (simplified - assumes camera FOV)
        fov_deg = 60.0  # Approximate FOV
        heading = (offset / frame_width) * fov_deg
        
        return heading


class EnhancedFrontCV:
    """Enhanced front camera CV processing"""
    
    def __init__(self, cuda_accelerator: Optional[CUDAAccelerator] = None):
        self.cuda_accelerator = cuda_accelerator or CUDAAccelerator()
        self.prop_detector = TaskPropDetector(cuda_accelerator)
        self.vp_detector = VanishingPointDetector()
        self.line_detector = LineDetector(cuda_accelerator)
    
    def process_frame(self, frame) -> Dict:
        """
        Process frame and extract navigation clues
        
        Returns:
            Dictionary with navigation clues
        """
        h, w = frame.shape[:2]
        
        # Task prop detection
        buoys = self.prop_detector.detect_buoy(frame)
        gates = self.prop_detector.detect_gate(frame)
        
        # Vanishing point detection
        vp = self.vp_detector.detect(frame)
        vp_heading = None
        if vp:
            vp_heading = self.vp_detector.get_heading_from_vp(vp, w)
        
        # Enhanced line detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dominant_angle, line_segments = self.line_detector.analyze_lines(gray)
        
        return {
            'buoys': buoys,
            'gates': gates,
            'vanishing_point': vp,
            'vp_heading': vp_heading,
            'dominant_line_angle': dominant_angle,
            'line_segments': line_segments,
        }

