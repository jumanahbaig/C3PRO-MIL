#!/usr/bin/env python3
"""
Quick Test Script for Lambda Labs Setup
Tests GPU environment and .npz file before running full clustering

Usage:
    python quick_test.py --npz-file your_file.npz
"""

import numpy as np
import pandas as pd
import sys
import time
import argparse
from pathlib import Path

def test_gpu_imports():
    """Test GPU library imports"""
    print("🧪 Testing GPU library imports...")
    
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

def test_gpu_functionality():
    """Test basic GPU functionality"""
    print("🧪 Testing GPU functionality...")
    
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print(f"   ✅ GPU detected: {result.stdout.strip()}")
        else:
            print("   ❌ nvidia-smi failed")
            return False
    except Exception as e:
        print(f"   ❌ GPU detection failed: {e}")
        return False
    
    # Test cuML clustering
    try:
        import cupy as cp
        from cuml.cluster import KMeans as cuKMeans
        
        print("   🧪 Testing GPU clustering...")
        test_data = cp.random.randn(1000, 50, dtype=cp.float32)
        gpu_kmeans = cuKMeans(n_clusters=5, random_state=42)
        labels = gpu_kmeans.fit_predict(test_data)
        n_clusters = len(cp.unique(labels))
        print(f"   ✅ GPU clustering test successful: {n_clusters} clusters found")
        
        # Clean up GPU memory
        del test_data, gpu_kmeans, labels
        cp.get_default_memory_pool().free_all_blocks()
        
        return True
        
    except Exception as e:
        print(f"   ❌ GPU clustering test failed: {e}")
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
        
        # Memory estimation for clustering
        memory_gb = features.nbytes / 1e9
        if memory_gb > 50:
            print(f"   ⚠️  Large dataset ({memory_gb:.1f} GB) - will use sampling for UMAP")
        elif memory_gb > 10:
            print(f"   ✅ Medium dataset ({memory_gb:.1f} GB) - good for GPU clustering")
        else:
            print(f"   ✅ Small dataset ({memory_gb:.1f} GB) - fast clustering expected")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Error testing .npz file: {e}")
        return False

def estimate_clustering_time(features_shape):
    """Estimate clustering time based on dataset size"""
    n_cells, n_features = features_shape
    
    print("⏱️  Clustering time estimation:")
    
    # Base estimates (empirical)
    if n_cells < 1000000:  # < 1M cells
        umap_time = 2  # minutes
        clustering_time = 1  # minutes
        total_time = 5  # minutes (with overhead)
    elif n_cells < 5000000:  # 1-5M cells  
        umap_time = 5
        clustering_time = 2
        total_time = 10
    elif n_cells < 20000000:  # 5-20M cells
        umap_time = 15
        clustering_time = 5  
        total_time = 25
    else:  # > 20M cells
        umap_time = 25
        clustering_time = 10
        total_time = 40
    
    print(f"   📊 Dataset size: {n_cells:,} cells, {n_features} features")
    print(f"   ⏱️  Estimated UMAP time: ~{umap_time} minutes")
    print(f"   ⏱️  Estimated clustering time: ~{clustering_time} minutes") 
    print(f"   ⏱️  Total estimated time: ~{total_time} minutes")
    
    # Cost estimation (A100 40GB at $1.10/h)
    cost_per_hour = 1.10
    estimated_cost = (total_time / 60) * cost_per_hour
    print(f"   💰 Estimated cost (A100 40GB): ~${estimated_cost:.2f}")

def main():
    parser = argparse.ArgumentParser(description="Quick test for Lambda Labs setup")
    parser.add_argument('--npz-file', help='Path to .npz file to test (optional)')
    args = parser.parse_args()
    
    print("="*70)
    print("🧪 LAMBDA LABS QUICK TEST")
    print("="*70)
    
    all_tests_passed = True
    
    # Test 1: GPU imports
    if not test_gpu_imports():
        all_tests_passed = False
    
    print()
    
    # Test 2: GPU functionality
    if not test_gpu_functionality():
        all_tests_passed = False
    
    print()
    
    # Test 3: NPZ file (if provided)
    if args.npz_file:
        if not test_npz_file(args.npz_file):
            all_tests_passed = False
        else:
            # Load for time estimation
            data = np.load(args.npz_file, allow_pickle=True)
            features = data['features']
            print()
            estimate_clustering_time(features.shape)
    else:
        print("🔍 No .npz file provided - skipping file test")
        print("   Use: python quick_test.py --npz-file your_file.npz")
    
    print()
    print("="*70)
    
    if all_tests_passed:
        print("✅ ALL TESTS PASSED!")
        print("="*70)
        print("🚀 Ready for clustering!")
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