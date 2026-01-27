"""
GPU management utilities

Handles GPU detection, memory management, and cleanup across the pipeline.
"""

import subprocess
import warnings
from typing import Optional, Tuple, List
import gc


class GPUManager:
    """
    Detect and manage GPU resources
    
    Provides:
    - GPU availability detection
    - Memory information queries
    - Aggressive memory cleanup
    - Multi-GPU detection
    
    Example:
        gpu = GPUManager()
        if gpu.available:
            print(f"Using GPU with {gpu.memory_gb}GB memory")
            # ... do GPU work ...
            gpu.cleanup()  # Clean up after use
    """
    
    def __init__(self):
        """Initialize GPU manager and detect available GPUs"""
        self.available = self._detect_gpu()
        self.memory_gb = self._get_memory() if self.available else 0
        self.n_gpus = self._count_gpus() if self.available else 0
        self.gpu_info = self._get_gpu_info() if self.available else []
    
    def _detect_gpu(self) -> bool:
        """
        Detect if GPU is available via CuPy
        
        Returns:
            True if GPU available, False otherwise
        """
        try:
            import cupy as cp
            # Try to access GPU
            cp.cuda.Device(0).compute_capability
            return True
        except (ImportError, RuntimeError):
            return False
    
    def _count_gpus(self) -> int:
        """
        Count number of available GPUs
        
        Returns:
            Number of GPUs
        """
        try:
            import cupy as cp
            return cp.cuda.runtime.getDeviceCount()
        except:
            return 0
    
    def _get_memory(self) -> int:
        """
        Get total GPU memory in GB
        
        Returns:
            GPU memory in GB
        """
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                # Get first GPU memory
                memory_mb = int(result.stdout.strip().split('\n')[0])
                return memory_mb // 1024
        except:
            pass
        return 0
    
    def _get_gpu_info(self) -> List[dict]:
        """
        Get detailed information about all GPUs
        
        Returns:
            List of dicts with GPU information
        """
        gpus = []
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,memory.free', 
                 '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                for line in result.stdout.strip().split('\n'):
                    parts = line.split(', ')
                    if len(parts) >= 5:
                        gpus.append({
                            'index': int(parts[0]),
                            'name': parts[1],
                            'memory_total_mb': int(parts[2]),
                            'memory_used_mb': int(parts[3]),
                            'memory_free_mb': int(parts[4])
                        })
        except:
            pass
        return gpus
    
    def get_memory_info(self) -> Tuple[int, int, int]:
        """
        Get current GPU memory usage
        
        Returns:
            Tuple of (used_bytes, total_bytes, free_bytes)
        """
        if not self.available:
            return 0, 0, 0
        
        try:
            import cupy as cp
            mempool = cp.get_default_memory_pool()
            used_bytes = mempool.used_bytes()
            total_bytes = mempool.total_bytes()
            free_bytes = cp.cuda.runtime.memGetInfo()[0]
            return used_bytes, total_bytes, free_bytes
        except:
            return 0, 0, 0
    
    def get_free_memory_gb(self) -> float:
        """
        Get free GPU memory in GB
        
        Returns:
            Free memory in GB
        """
        _, _, free_bytes = self.get_memory_info()
        return free_bytes / 1e9
    
    def cleanup(self):
        """
        Aggressive GPU memory cleanup
        
        Performs:
        - Python garbage collection
        - CuPy memory pool cleanup
        - CUDA synchronization
        - PyTorch cache clearing (if available)
        """
        if not self.available:
            return
        
        try:
            # Force Python garbage collection
            gc.collect()
            
            # Clear CuPy memory pool
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            
            # Force CUDA context synchronization
            cp.cuda.runtime.deviceSynchronize()
            
            # Clear PyTorch cache if available
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            except ImportError:
                pass
                
        except Exception as e:
            warnings.warn(f"GPU cleanup warning: {e}")
    
    def set_device(self, device_id: int):
        """
        Set active GPU device
        
        Args:
            device_id: GPU device index
        """
        if not self.available:
            warnings.warn("No GPU available")
            return
        
        if device_id >= self.n_gpus:
            raise ValueError(f"Invalid device ID {device_id}. Only {self.n_gpus} GPUs available.")
        
        try:
            import cupy as cp
            cp.cuda.Device(device_id).use()
        except Exception as e:
            warnings.warn(f"Failed to set GPU device: {e}")
    
    def print_info(self):
        """Print GPU information"""
        if not self.available:
            print("❌ No GPU available")
            return
        
        print(f"✅ GPU available: {self.n_gpus} device(s)")
        print(f"   Total memory: {self.memory_gb}GB")
        
        for gpu in self.gpu_info:
            print(f"\n   GPU {gpu['index']}: {gpu['name']}")
            print(f"      Total: {gpu['memory_total_mb']/1024:.1f}GB")
            print(f"      Used: {gpu['memory_used_mb']/1024:.1f}GB")
            print(f"      Free: {gpu['memory_free_mb']/1024:.1f}GB")
        
        # Current memory usage
        used, total, free = self.get_memory_info()
        if used > 0:
            print(f"\n   Current process:")
            print(f"      Used: {used/1e9:.1f}GB")
            print(f"      Free: {free/1e9:.1f}GB")
    
    def __repr__(self):
        if self.available:
            return f"GPUManager(available=True, n_gpus={self.n_gpus}, memory={self.memory_gb}GB)"
        else:
            return "GPUManager(available=False)"


# Convenience functions for backward compatibility
def detect_gpu() -> bool:
    """Check if GPU is available (legacy function)"""
    gpu = GPUManager()
    return gpu.available


def cleanup_gpu():
    """Perform GPU cleanup (legacy function)"""
    gpu = GPUManager()
    gpu.cleanup()
