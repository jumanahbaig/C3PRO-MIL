#!/usr/bin/env python3
"""
Quick Test Script for Lambda Labs Multi-GPU Setup
Tests GPU environment and .npz file before running multi-GPU clustering

Usage:
    python quick_test.py --npz-file your_file.npz
"""

import numpy as np
import pandas as pd
import sys
import time
import argparse
from pathlib import Path

def test_basic_gpu_imports():
    """Test basic GPU library imports"""
    print("🧪 Testing basic GPU library imports...")
    
    try:
        import cuml
        print(f"   ✅ cuML version: {cuml.__version__}")
    except ImportError as e:
        print(f"   ❌ cuML import failed: {e}")
        return False
    
    try:
        import cupy as cp
        print(f"   ✅ CuPy version: {cp.__version__}")
    except ImportError as e:
        print(f"   ❌ CuPy import failed: {e}")
        return False
    
    return True

def test_multi_gpu_imports():
    """Test multi-GPU library imports"""
    print("🧪 Testing multi-GPU library imports...")
    
    try:
        from dask_cuda import LocalCUDACluster
        print(f"   ✅ Dask-CUDA available")
    except ImportError as e:
        print(f"   ❌ Dask-CUDA import failed: {e}")
        return False
    
    try:
        from dask.distributed import Client
        import dask.array as da
        print(f"   ✅ Dask distributed available")
    except ImportError as e:
        print(f"   ❌ Dask distributed import failed: {e}")
        return False
    
    try:
        from cuml.dask.cluster import KMeans as cuKMeansDask
        from cuml.dask.manifold import UMAP as cuUMAPDask
        print(f"   ✅ cuML Dask extensions available")
    except ImportError as e:
        print(f"   ❌ cuML Dask extensions import failed: {e}")
        return False
    
    return True

def test_gpu_functionality():
    """Test basic GPU functionality and count GPUs"""
    print("🧪 Testing GPU functionality...")
    
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv,noheader'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            gpu_info = result.stdout.strip().split('\n')
            print(f"   ✅ Found {len(gpu_info)} GPU(s):")
            for i, info in enumerate(gpu_info):
                print(f"      GPU {i}: {info}")
            gpu_count = len(gpu_info)
        else:
            print("   ❌ nvidia-smi failed")
            return False, 0
    except Exception as e:
        print(f"   ❌ GPU detection failed: {e}")
        return False, 0
    
    # Test cuML clustering
    try:
        import cupy as cp
        from cuml.cluster import KMeans as cuKMeans
        
        print("   🧪 Testing single GPU clustering...")
        test_data = cp.random.randn(1000, 50, dtype=cp.float32)
        gpu_kmeans = cuKMeans(n_clusters=5, random_state=42)
        labels = gpu_kmeans.fit_predict(test_data)
        n_clusters = len(cp.unique(labels))
        print(f"   ✅ Single GPU clustering test successful: {n_clusters} clusters found")
        
        # Clean up GPU memory
        del test_data, gpu_kmeans, labels
        cp.get_default_memory_pool().free_all_blocks()
        
        return True, gpu_count
        
    except Exception as e:
        print(f"   ❌ GPU clustering test failed: {e}")
        return False, gpu_count

def test_multi_gpu_functionality(gpu_count):
    """Test multi-GPU cluster creation"""
    print("🧪 Testing multi-GPU cluster functionality...")
    
    if gpu_count < 2:
        print("   ⚠️  Only 1 GPU detected - multi-GPU features will use single GPU fallback")
        return True
    
    try:
        from dask_cuda import LocalCUDACluster
        from dask.distributed import Client
        
        print(f"   🚀 Attempting to create cluster with {gpu_count} GPUs...")
        
        # Create a minimal cluster for testing
        cluster = LocalCUDACluster(
            n_workers=min(gpu_count, 2),  # Test with max 2 workers for speed
            threads_per_worker=1,
            memory_limit='auto',
            device_memory_limit='0.1',  # Use minimal memory for test
            protocol='tcp',
            dashboard_address=None
        )
        
        client = Client(cluster)
        print(f"   ✅ Multi-GPU cluster created successfully")
        print(f"   📊 Workers: {len(client.scheduler_info()['workers'])}")
        
        # Test basic distributed operation
        import dask.array as da
        test_array = da.random.random((1000, 100), chunks=(500, 100))
        result = test_array.sum().compute()
        print(f"   ✅ Distributed computation test successful")
        
        # Cleanup
        client.close()
        cluster.close()
        
        return True
        
    except Exception as e:
        print(f"   ❌ Multi-GPU cluster test failed: {e}")
        print("   ⚠️  Will fallback to single GPU mode during clustering")
        return False

def test_npz_file(npz_path):
    """Test .npz file format and content"""
    print(f"🧪 Testing .npz file: {npz_path}")
    
    if not Path(npz_path).exists():
        print(f"   ❌ File not found: {npz_path}")
        return False
    
    try:
        # Load file
        start_time = time.time()
        data = np.load(npz_path, allow_pickle=True)
        load_time = time.time() - start_time
        
        print(f"   ✅ File loaded successfully in {load_time:.1f}s")
        print(f"   📊 File size: {Path(npz_path).stat().st_size / 1e9:.1f} GB")
        
        # Check required keys
        required_keys = ['features', 'sample_info']
        available_keys = list(data.keys())
        print(f"   📊 Available keys: {available_keys}")
        
        missing_keys = [key for key in required_keys if key not in available_keys]
        if missing_keys:
            print(f"   ❌ Missing required keys: {missing_keys}")
            return False
        
        # Check features
        features = data['features']
        print(f"   ✅ Features shape: {features.shape}")
        print(f"   📊 Total cells: {len(features):,}")
        print(f"   📊 Feature dimensions: {features.shape[1]}")
        print(f"   📊 Features dtype: {features.dtype}")
        print(f"   📊 Features memory: {features.nbytes / 1e9:.1f} GB")
        
        # Check sample_info
        sample_info_raw = data['sample_info']
        print(f"   📊 Sample info type: {type(sample_info_raw)}")
        
        # Convert to DataFrame
        if isinstance(sample_info_raw, np.ndarray):
            if sample_info_raw.ndim == 0:
                sample_info = pd.DataFrame(sample_info_raw.item())
            else:
                sample_info = pd.DataFrame(sample_info_raw.tolist())
        else:
            sample_info = pd.DataFrame(sample_info_raw)
        
        print(f"   ✅ Sample info shape: {sample_info.shape}")
        print(f"   📊 Sample info columns: {list(sample_info.columns)}")
        
        if 'slide_name' in sample_info.columns:
            n_slides = sample_info['slide_name'].nunique()
            print(f"   📊 Unique slides: {n_slides}")
        
        # Check data consistency
        if len(features) != len(sample_info):
            print(f"   ⚠️  Warning: Features ({len(features)}) and sample_info ({len(sample_info)}) length mismatch")
        else:
            print(f"   ✅ Data consistency check passed")
        
        return features.shape
        
    except Exception as e:
        print(f"   ❌ Error testing .npz file: {e}")
        return False

def estimate_clustering_time(features_shape, gpu_count, multi_gpu_available):
    """Estimate clustering time based on dataset size and GPU configuration"""
    n_cells, n_features = features_shape
    
    print("⏱️  Clustering time estimation:")
    print(f"   📊 Dataset: {n_cells:,} cells, {n_features} features")
    print(f"   📊 GPUs available: {gpu_count}")
    print(f"   📊 Multi-GPU libraries: {'Available' if multi_gpu_available else 'Not available'}")
    
    # Memory requirements (rough estimates)
    features_gb = (n_cells * n_features * 4) / 1e9  # float32
    print(f"   📊 Feature memory: {features_gb:.1f} GB")
    
    # Time estimates based on GPU configuration
    if multi_gpu_available and gpu_count >= 4:
        # Multi-GPU estimates
        umap_time = max(20, n_cells / 500000)  # ~2M cells per minute
        clustering_time = max(5, n_cells / 2000000)  # ~4M cells per minute
        total_time = umap_time + clustering_time + 10  # +10 for overhead
        cost_per_hour = 8.0 * gpu_count  # Estimate for multi-GPU instance
        mode = f"Multi-GPU ({gpu_count} GPUs)"
    elif gpu_count >= 2:
        # Dual GPU estimates
        umap_time = max(30, n_cells / 300000)
        clustering_time = max(10, n_cells / 1000000)
        total_time = umap_time + clustering_time + 10
        cost_per_hour = 4.0 * gpu_count
        mode = f"Dual-GPU ({gpu_count} GPUs)"
    else:
        # Single GPU estimates (with potential sampling)
        if n_cells > 5000000:
            print(f"   ⚠️  Large dataset will use sampling for single GPU")
            effective_cells = 5000000
        else:
            effective_cells = n_cells
        
        umap_time = max(15, effective_cells / 200000)
        clustering_time = max(5, effective_cells / 800000)
        total_time = umap_time + clustering_time + 5
        cost_per_hour = 2.0
        mode = "Single GPU"
    
    print(f"   ⏱️  Processing mode: {mode}")
    print(f"   ⏱️  Estimated UMAP time: ~{umap_time:.0f} minutes")
    print(f"   ⏱️  Estimated clustering time: ~{clustering_time:.0f} minutes")
    print(f"   ⏱️  Total estimated time: ~{total_time:.0f} minutes ({total_time/60:.1f} hours)")
    
    # Cost estimation
    estimated_cost = (total_time / 60) * cost_per_hour
    print(f"   💰 Estimated cost: ~${estimated_cost:.2f}")
    
    # Recommendations
    if features_gb > 100 and gpu_count >= 8:
        print(f"   💡 Recommendation: Use --chunk-size-gb 25 for optimal memory usage")
    elif features_gb > 50 and gpu_count >= 4:
        print(f"   💡 Recommendation: Use --chunk-size-gb 20 for optimal memory usage")

def main():
    parser = argparse.ArgumentParser(description="Quick test for Lambda Labs multi-GPU setup")
    parser.add_argument('--npz-file', help='Path to .npz file to test (optional)')
    args = parser.parse_args()
    
    print("="*70)
    print("🧪 LAMBDA LABS MULTI-GPU CLUSTERING TEST")
    print("="*70)
    
    all_tests_passed = True
    multi_gpu_available = False
    gpu_count = 0
    
    # Test 1: Basic GPU imports
    if not test_basic_gpu_imports():
        all_tests_passed = False
    
    print()
    
    # Test 2: Multi-GPU imports
    multi_gpu_available = test_multi_gpu_imports()
    if not multi_gpu_available:
        print("   ⚠️  Multi-GPU libraries not available - will use single GPU fallback")
    
    print()
    
    # Test 3: GPU functionality
    gpu_test_passed, gpu_count = test_gpu_functionality()
    if not gpu_test_passed:
        all_tests_passed = False
    
    print()
    
    # Test 4: Multi-GPU functionality (if available)
    if multi_gpu_available and gpu_count > 1:
        multi_gpu_test_passed = test_multi_gpu_functionality(gpu_count)
        if not multi_gpu_test_passed:
            print("   ⚠️  Multi-GPU cluster test failed - will use single GPU fallback")
    
    print()
    
    # Test 5: NPZ file (if provided)
    features_shape = None
    if args.npz_file:
        features_shape = test_npz_file(args.npz_file)
        if not features_shape:
            all_tests_passed = False
        else:
            print()
            estimate_clustering_time(features_shape, gpu_count, multi_gpu_available)
    else:
        print("🔍 No .npz file provided - skipping file test")
        print("   Use: python quick_test.py --npz-file your_file.npz")
    
    print()
    print("="*70)
    
    if all_tests_passed:
        print("✅ ALL TESTS PASSED!")
        print("="*70)
        
        if multi_gpu_available and gpu_count > 1:
            print("🚀 Multi-GPU clustering ready!")
            if args.npz_file:
                print(f"   Next step: python lambda_labs_clustering.py --npz-file {args.npz_file} --multi-gpu")
            else:
                print("   Next step: python lambda_labs_clustering.py --npz-file YOUR_FILE.npz --multi-gpu")
        else:
            print("🚀 Single GPU clustering ready!")
            if args.npz_file:
                print(f"   Next step: python lambda_labs_clustering.py --npz-file {args.npz_file}")
            else:
                print("   Next step: python lambda_labs_clustering.py --npz-file YOUR_FILE.npz")
    else:
        print("❌ SOME TESTS FAILED!")
        print("="*70)
        print("🔧 Please fix the issues above before running clustering")
        print("   Check the setup guide: GUIDE_LAMBDA_LABS.md")
    
    print("="*70)

if __name__ == "__main__":
    main() 