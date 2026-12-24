"""Optimization utilities for Jetson Orin Nano"""

import torch
import numpy as np
from typing import Optional, Dict
import os


class OrinOptimizer:
    """Optimization utilities for Jetson Orin Nano"""
    
    def __init__(self):
        """Initialize optimizer"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tensorrt_available = self._check_tensorrt()
    
    def _check_tensorrt(self) -> bool:
        """Check if TensorRT is available"""
        try:
            import tensorrt
            return True
        except ImportError:
            return False
    
    def optimize_model_for_tensorrt(
        self,
        model,
        input_shape: tuple,
        output_path: Optional[str] = None,
        precision: str = "fp16",
    ) -> Optional[str]:
        """
        Optimize model for TensorRT
        
        Args:
            model: PyTorch model
            input_shape: Input shape (C, H, W)
            output_path: Output path for optimized model
            precision: Precision mode ("fp32", "fp16", "int8")
        
        Returns:
            Path to optimized model, or None if failed
        """
        if not self.tensorrt_available:
            print("TensorRT not available, skipping optimization")
            return None
        
        try:
            # This is a placeholder - actual TensorRT conversion requires
            # model export to ONNX, then TensorRT conversion
            print(f"TensorRT optimization not fully implemented")
            print(f"Would optimize model with shape {input_shape}, precision {precision}")
            return None
        except Exception as e:
            print(f"TensorRT optimization failed: {e}")
            return None
    
    def quantize_model(
        self,
        model,
        quantization_type: str = "int8",
    ):
        """
        Quantize model for faster inference
        
        Args:
            model: PyTorch model
            quantization_type: "int8" or "fp16"
        
        Returns:
            Quantized model
        """
        if quantization_type == "int8":
            # Dynamic quantization
            try:
                model_quantized = torch.quantization.quantize_dynamic(
                    model, {torch.nn.Linear}, dtype=torch.qint8
                )
                return model_quantized
            except Exception as e:
                print(f"INT8 quantization failed: {e}")
                return model
        
        elif quantization_type == "fp16":
            # FP16 quantization
            try:
                model = model.half()
                return model
            except Exception as e:
                print(f"FP16 quantization failed: {e}")
                return model
        
        return model
    
    def optimize_cuda_kernels(self):
        """Optimize CUDA kernel settings"""
        if not torch.cuda.is_available():
            return
        
        # Set CUDA optimization flags
        os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
    
    def get_memory_info(self) -> Dict:
        """Get GPU memory information"""
        if not torch.cuda.is_available():
            return {'available': False}
        
        return {
            'available': True,
            'total': torch.cuda.get_device_properties(0).total_memory,
            'allocated': torch.cuda.memory_allocated(0),
            'cached': torch.cuda.memory_reserved(0),
        }
    
    def clear_cache(self):
        """Clear CUDA cache"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

