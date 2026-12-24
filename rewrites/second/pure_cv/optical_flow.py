"""Optical flow processing for motion estimation"""

import cv2
import numpy as np
import math
from typing import Tuple, Optional
from utils.cuda_utils import CUDAAccelerator


class OpticalFlowProcessor:
    """Process optical flow for motion estimation"""
    
    def __init__(self, cuda_accelerator: Optional[CUDAAccelerator] = None):
        self.cuda_accelerator = cuda_accelerator or CUDAAccelerator()
        self.prev_gray = None
    
    def compute_affine_from_flow(self, prev_gray, curr_gray) -> Tuple[float, float, float, int]:
        """Estimate in-plane rotation (yaw) and translation from feature flow"""
        try:
            p0 = None
            p1 = None
            st = None
            
            if self.cuda_accelerator.cuda_enabled:
                p0_gpu = self.cuda_accelerator.detect_features(prev_gray)
                if p0_gpu is not None:
                    p1, st, err = self.cuda_accelerator.track_features(prev_gray, curr_gray, p0_gpu)
                    if isinstance(p0_gpu, cv2.cuda_GpuMat):
                        p0 = p0_gpu.download()
                    else:
                        p0 = p0_gpu
            else:
                p0 = cv2.goodFeaturesToTrack(
                    prev_gray,
                    maxCorners=500,
                    qualityLevel=0.01,
                    minDistance=7,
                    blockSize=7,
                )
                if p0 is not None:
                    p1, st, err = cv2.calcOpticalFlowPyrLK(
                        prev_gray,
                        curr_gray,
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
            # In-plane rotation (radians)
            yaw_rad = math.atan2(a01, a00)
            tx, ty = M[0, 2], M[1, 2]
            inl = int(inliers.sum()) if inliers is not None else len(good_p0)
            
            return yaw_rad, tx, ty, inl
        
        except Exception:
            return 0.0, 0.0, 0.0, 0
    
    def compute_farneback_flow(self, prev_gray, curr_gray):
        """Compute dense optical flow using Farneback method"""
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        return flow
    
    def get_flow_vectors(self, prev_gray, curr_gray, max_points=200):
        """Get sparse flow vectors for visualization"""
        p0 = None
        
        if self.cuda_accelerator.cuda_enabled:
            p0_gpu = self.cuda_accelerator.detect_features(prev_gray)
            if p0_gpu is not None:
                p1, st, err = self.cuda_accelerator.track_features(prev_gray, curr_gray, p0_gpu)
                if isinstance(p0_gpu, cv2.cuda_GpuMat):
                    p0 = p0_gpu.download()
                else:
                    p0 = p0_gpu
        else:
            p0 = cv2.goodFeaturesToTrack(
                prev_gray,
                maxCorners=max_points,
                qualityLevel=0.02,
                minDistance=9,
                blockSize=7,
            )
            if p0 is not None:
                p1, st, err = cv2.calcOpticalFlowPyrLK(
                    prev_gray, curr_gray, p0, None
                )
        
        if p0 is None or p1 is None or st is None:
            return None, None
        
        good0 = p0[st.flatten() == 1]
        good1 = p1[st.flatten() == 1]
        
        return good0, good1

