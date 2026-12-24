"""Line detection using Hough transform"""

import cv2
import numpy as np
import math
from typing import Tuple, List, Optional
from utils.cuda_utils import CUDAAccelerator


class LineDetector:
    """Detect lines and extract dominant orientation"""
    
    def __init__(self, cuda_accelerator: Optional[CUDAAccelerator] = None):
        self.cuda_accelerator = cuda_accelerator or CUDAAccelerator()
    
    def analyze_lines(self, gray) -> Tuple[Optional[float], List]:
        """Find dominant line orientation using Hough transform"""
        # Detect edges
        if self.cuda_accelerator.cuda_enabled:
            edges = self.cuda_accelerator.detect_edges(gray)
        else:
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        # Detect lines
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
        
        # Normalize angle to [-90, 90] for roll-like cue
        angles = [((a + 90) % 180) - 90 for a in angles]
        dominant = float(np.median(angles))
        
        return dominant, segs

