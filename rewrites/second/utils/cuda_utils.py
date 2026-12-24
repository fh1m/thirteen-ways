"""CUDA acceleration utilities for OpenCV operations"""

import cv2
import numpy as np
from typing import Optional


class CUDAAccelerator:
    """Manages CUDA-accelerated OpenCV operations"""
    
    def __init__(self):
        self.cuda_enabled = False
        self.cuda_gftt = None
        self.cuda_pyrLK = None
        self.cuda_canny = None
        self._initialize_cuda()
    
    def _initialize_cuda(self):
        """Initialize CUDA-accelerated OpenCV operations"""
        try:
            if hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self.cuda_enabled = True
                
                # GoodFeaturesToTrack detector (CUDA)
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
                
                # Sparse PyrLK Optical Flow (CUDA)
                try:
                    self.cuda_pyrLK = cv2.cuda.SparsePyrLKOpticalFlow_create(
                        winSize=(21, 21), maxLevel=3, iters=30
                    )
                except Exception:
                    self.cuda_pyrLK = None
                
                # Canny (CUDA)
                try:
                    self.cuda_canny = cv2.cuda.createCannyEdgeDetector(
                        50, 150, apertureSize=3, L2gradient=False
                    )
                except Exception:
                    self.cuda_canny = None
        except Exception:
            self.cuda_enabled = False
    
    def detect_features(self, gray_image):
        """Detect features using CUDA if available, otherwise CPU"""
        if self.cuda_enabled and self.cuda_gftt is not None:
            try:
                gpu_img = cv2.cuda_GpuMat()
                gpu_img.upload(gray_image)
                kp = self.cuda_gftt.detect(gpu_img)
                if kp is not None and len(kp) > 0:
                    return cv2.cuda_GpuMat(np.float32(kp).reshape(-1, 1, 2))
            except Exception:
                pass
        
        # CPU fallback
        import numpy as np
        p0 = cv2.goodFeaturesToTrack(
            gray_image,
            maxCorners=500,
            qualityLevel=0.01,
            minDistance=7,
            blockSize=7,
        )
        if p0 is not None:
            return np.float32(p0).reshape(-1, 1, 2)
        return None
    
    def track_features(self, prev_gray, curr_gray, p0):
        """Track features using CUDA if available, otherwise CPU"""
        if self.cuda_enabled and self.cuda_pyrLK is not None and isinstance(p0, cv2.cuda_GpuMat):
            try:
                gpu_prev = cv2.cuda_GpuMat()
                gpu_curr = cv2.cuda_GpuMat()
                gpu_prev.upload(prev_gray)
                gpu_curr.upload(curr_gray)
                
                p1, st, err = self.cuda_pyrLK.calc(gpu_prev, gpu_curr, p0, None)
                return p1.download() if p1 is not None else None, \
                       st.download() if st is not None else None, \
                       err
            except Exception:
                pass
        
        # CPU fallback
        import numpy as np
        if isinstance(p0, cv2.cuda_GpuMat):
            p0 = p0.download()
        if p0 is None:
            return None, None, None
        
        p1, st, err = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            p0,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        return p1, st, err
    
    def detect_edges(self, gray_image):
        """Detect edges using CUDA if available, otherwise CPU"""
        if self.cuda_enabled and self.cuda_canny is not None:
            try:
                gpu_img = cv2.cuda_GpuMat()
                gpu_img.upload(gray_image)
                gpu_edges = self.cuda_canny.detect(gpu_img)
                return gpu_edges.download()
            except Exception:
                pass
        
        # CPU fallback
        return cv2.Canny(gray_image, 50, 150, apertureSize=3)

