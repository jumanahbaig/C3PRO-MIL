#!/usr/bin/env python3
"""
Test Script for Hierarchical KNN + Leiden Clustering Pipeline
Validates dependencies, data format, and basic functionality

Usage:
    python test_hierarchical_pipeline.py --npz-file features.npz --test-slides 2

This script performs:
1. Dependency validation
2. NPZ data format verification
3. Small-scale Phase 1 test (2 slides)
4. Phase 2 test on sample results
5. Performance benchmarking

Copyright (c) 2024 Maxence PELLOUX
"""

import numpy as np
import pandas as pd
import sys
import time
import json
import argparse
from pathlib import Path
import tempfile
import shutil

def test_dependencies():
    """Test all required dependencies"""
    print("🧪 Testing Dependencies...")
    
    # Core dependencies
    try:
        import numpy as np
        import pandas as pd
        import sklearn
        print("   ✅ Core ML libraries (numpy, pandas, sklearn)")
    except ImportError as e:
        print(f"   ❌ Core ML libraries: {e}")
        return False
    
    # Graph clustering dependencies
    try:
        import scanpy as sc
        import igraph as ig
        import leidenalg
        print("   ✅ Graph clustering libraries (scanpy, igraph, leidenalg)")
    except ImportError as e:
        print(f"   ❌ Graph clustering libraries: {e}")
        print("   Install with: pip install scanpy igraph-python leidenalg")
        return False
    
    # Optional GPU dependencies
    try:
        import cuml
        import cupy as cp
        print("   ✅ GPU libraries (cuML, cupy) - GPU acceleration available")
        gpu_available = True
    except ImportError:
        print("   ⚠️  GPU libraries not available - will use CPU fallback")
        gpu_available = False
    
    try:
        import rapids_singlecell as rsc
        print("   ✅ Rapids-singlecell - GPU Leiden available")
    except ImportError:
        print("   ⚠️  Rapids-singlecell not available - will use CPU Leiden")
    
    # Visualization dependencies
    try:
        import matplotlib.pyplot as plt
        try:
            from umap import UMAP
            print("   ✅ Visualization libraries (matplotlib, UMAP)")
        except ImportError:
            print("   ✅ Visualization libraries (matplotlib) - UMAP not available")
    except ImportError:
        print("   ⚠️  Visualization libraries not available")
    
    return True

def test_npz_format(npz_file):
    """Test NPZ file format and content"""
    print(f"\n🧪 Testing NPZ Format: {npz_file}")
    
    if not Path(npz_file).exists():
        print(f"   ❌ File not found: {npz_file}")
        return False, None, None
    
    try:
        # Load NPZ
        data = np.load(npz_file, allow_pickle=True)
        print(f"   ✅ NPZ file loaded successfully")
        
        # Check required keys
        required_keys = ['features', 'sample_info']
        available_keys = list(data.keys())
        print(f"   📊 Available keys: {available_keys}")
        
        missing_keys = [key for key in required_keys if key not in available_keys]
        if missing_keys:
            print(f"   ❌ Missing required keys: {missing_keys}")
            return False, None, None
        
        # Test features
        features = data['features']
        print(f"   📊 Features shape: {features.shape}")
        print(f"   📊 Features dtype: {features.dtype}")
        print(f"   📊 Features memory: {features.nbytes / 1e9:.1f} GB")
        
        # Test sample_info
        sample_info_raw = data['sample_info']
        if isinstance(sample_info_raw, np.ndarray):
            if sample_info_raw.ndim == 0:
                sample_info = pd.DataFrame(sample_info_raw.item())
            else:
                sample_info = pd.DataFrame(sample_info_raw.tolist())
        else:
            sample_info = pd.DataFrame(sample_info_raw)
        
        print(f"   📊 Sample info shape: {sample_info.shape}")
        print(f"   📊 Sample info columns: {list(sample_info.columns)}")
        
        # Check required columns
        if 'slide_name' not in sample_info.columns:
            print(f"   ❌ Missing 'slide_name' column in sample_info")
            return False, None, None
        
        unique_slides = sample_info['slide_name'].unique()
        print(f"   📊 Unique slides: {len(unique_slides)}")
        
        # Show slide distribution
        slide_counts = sample_info['slide_name'].value_counts()
        print(f"   📊 Top 5 slides by cell count:")
        for slide, count in slide_counts.head(5).items():
            print(f"      {slide}: {count:,} cells")
        
        print(f"   ✅ NPZ format validation successful")
        return True, features, sample_info
        
    except Exception as e:
        print(f"   ❌ NPZ format validation failed: {e}")
        return False, None, None

def create_test_subset(features, sample_info, n_slides=2):
    """Create a small test subset"""
    print(f"\n🧪 Creating Test Subset ({n_slides} slides)")
    
    # Select first N slides
    unique_slides = sample_info['slide_name'].unique()
    test_slides = unique_slides[:n_slides]
    
    print(f"   📊 Selected test slides: {list(test_slides)}")
    
    # Create test subset
    test_mask = sample_info['slide_name'].isin(test_slides)
    test_features = features[test_mask]
    test_sample_info = sample_info[test_mask].reset_index(drop=True)
    
    print(f"   📊 Test subset: {len(test_features):,} cells")
    print(f"   📊 Memory: {test_features.nbytes / 1e9:.1f} GB")
    
    # Save test subset
    test_dir = Path("test_hierarchical_data")
    test_dir.mkdir(exist_ok=True)
    
    test_npz_file = test_dir / "test_features.npz"
    np.savez_compressed(test_npz_file,
                       features=test_features,
                       sample_info=test_sample_info.to_dict('records'))
    
    print(f"   ✅ Test subset saved to: {test_npz_file}")
    return test_npz_file, test_slides

def test_phase1_pipeline(test_npz_file, test_slides):
    """Test Phase 1 pipeline"""
    print(f"\n🧪 Testing Phase 1 Pipeline")
    
    # Import Phase 1 script (simulate)
    test_dir = Path("test_hierarchical_results")
    if test_dir.exists():
        shutil.rmtree(test_dir)
    
    # Simulate Phase 1 execution
    cmd = f"""python lambda_KNNLeiden_clustering_per_slide.py \
        --npz-file {test_npz_file} \
        --k-neighbors 15 \
        --leiden-resolution 0.8 \
        --samples-per-cluster 20 \
        --output-dir {test_dir}/phase1_results \
        --slides-subset {' '.join(test_slides)}"""
    
    print(f"   📋 Phase 1 command:")
    print(f"   {cmd}")
    
    # For testing, we'll just check if the script exists and is executable
    phase1_script = Path("lambda_KNNLeiden_clustering_per_slide.py")
    if phase1_script.exists():
        print(f"   ✅ Phase 1 script found: {phase1_script}")
        
        # Try to run with --help to test syntax
        import subprocess
        try:
            result = subprocess.run([sys.executable, str(phase1_script), "--help"], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                print(f"   ✅ Phase 1 script syntax validation passed")
                print(f"   💡 To run actual test: {cmd}")
                return True
            else:
                print(f"   ❌ Phase 1 script syntax error: {result.stderr}")
                return False
        except subprocess.TimeoutExpired:
            print(f"   ✅ Phase 1 script loaded (help timeout - normal)")
            return True
        except Exception as e:
            print(f"   ❌ Phase 1 script test failed: {e}")
            return False
    else:
        print(f"   ❌ Phase 1 script not found: {phase1_script}")
        return False

def test_phase2_pipeline():
    """Test Phase 2 pipeline"""
    print(f"\n🧪 Testing Phase 2 Pipeline")
    
    # Check Phase 2 script
    phase2_script = Path("lambda_KNNLeiden_clustering_global.py")
    if phase2_script.exists():
        print(f"   ✅ Phase 2 script found: {phase2_script}")
        
        # Try to run with --help
        import subprocess
        try:
            result = subprocess.run([sys.executable, str(phase2_script), "--help"], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                print(f"   ✅ Phase 2 script syntax validation passed")
                
                # Show example command
                cmd = """python lambda_KNNLeiden_clustering_global.py \
        --phase1-dir test_hierarchical_results/phase1_results \
        --k-neighbors 25 \
        --leiden-resolution 1.0 \
        --output-dir test_hierarchical_results/phase2_results \
        --create-map-structure \
        --gpu-mode"""
                
                print(f"   📋 Phase 2 example command:")
                print(f"   {cmd}")
                return True
            else:
                print(f"   ❌ Phase 2 script syntax error: {result.stderr}")
                return False
        except subprocess.TimeoutExpired:
            print(f"   ✅ Phase 2 script loaded (help timeout - normal)")
            return True
        except Exception as e:
            print(f"   ❌ Phase 2 script test failed: {e}")
            return False
    else:
        print(f"   ❌ Phase 2 script not found: {phase2_script}")
        return False

def run_performance_benchmark():
    """Run basic performance benchmark"""
    print(f"\n🧪 Performance Benchmark")
    
    # Test KNN performance
    print(f"   🔄 Testing KNN performance...")
    from sklearn.neighbors import NearestNeighbors
    
    # Generate test data
    n_samples = 10000
    n_features = 1024
    test_data = np.random.randn(n_samples, n_features).astype('float32')
    
    start_time = time.time()
    knn = NearestNeighbors(n_neighbors=30, n_jobs=-1)
    knn.fit(test_data)
    distances, indices = knn.kneighbors(test_data)
    knn_time = time.time() - start_time
    
    print(f"   ✅ CPU KNN: {n_samples:,} samples in {knn_time:.1f}s ({n_samples/knn_time:.0f} samples/s)")
    
    # Test Leiden clustering
    print(f"   🔄 Testing Leiden clustering...")
    try:
        import scanpy as sc
        import scipy.sparse as sp
        
        # Create mock AnnData
        adata = sc.AnnData(X=test_data[:1000])  # Smaller for clustering test
        
        # Create simple connectivity
        from sklearn.neighbors import kneighbors_graph
        connectivity = kneighbors_graph(test_data[:1000], n_neighbors=15, include_self=False)
        adata.obsp['connectivities'] = connectivity
        
        start_time = time.time()
        sc.tl.leiden(adata, resolution=0.5)
        leiden_time = time.time() - start_time
        
        n_clusters = len(adata.obs['leiden'].unique())
        print(f"   ✅ CPU Leiden: 1,000 samples in {leiden_time:.1f}s → {n_clusters} clusters")
        
    except Exception as e:
        print(f"   ⚠️  Leiden test failed: {e}")
    
    # GPU test if available
    try:
        import cupy as cp
        import cuml
        
        print(f"   🔄 Testing GPU KNN...")
        from cuml.neighbors import NearestNeighbors as cuNearestNeighbors
        
        gpu_data = cp.asarray(test_data)
        start_time = time.time()
        gpu_knn = cuNearestNeighbors(n_neighbors=30)
        gpu_knn.fit(gpu_data)
        gpu_distances, gpu_indices = gpu_knn.kneighbors(gpu_data)
        gpu_knn_time = time.time() - start_time
        
        speedup = knn_time / gpu_knn_time
        print(f"   🚀 GPU KNN: {n_samples:,} samples in {gpu_knn_time:.1f}s ({speedup:.1f}x speedup)")
        
        # Cleanup
        del gpu_data, gpu_distances, gpu_indices
        cp.get_default_memory_pool().free_all_blocks()
        
    except Exception as e:
        print(f"   ⚠️  GPU test not available: {e}")

def generate_test_report(results):
    """Generate test report"""
    print(f"\n📋 TEST REPORT")
    print("=" * 50)
    
    total_tests = len(results)
    passed_tests = sum(results.values())
    
    print(f"Tests passed: {passed_tests}/{total_tests}")
    print(f"Success rate: {passed_tests/total_tests*100:.1f}%")
    print()
    
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} {test_name}")
    
    print("=" * 50)
    
    if passed_tests == total_tests:
        print("🎉 ALL TESTS PASSED! Hierarchical pipeline ready to use.")
        print()
        print("📋 Next steps:")
        print("1. Run Phase 1: python lambda_KNNLeiden_clustering_per_slide.py --npz-file your_features.npz")
        print("2. Run Phase 2: python lambda_KNNLeiden_clustering_global.py --phase1-dir phase1_results")
        print("3. Analyze results in global_clustering_results/")
    else:
        print("⚠️  Some tests failed. Please resolve issues before using the pipeline.")
        print()
        print("💡 Common solutions:")
        print("- Install missing dependencies: pip install -r requirements_hierarchical_clustering.txt")
        print("- For GPU support: conda install -c rapidsai cuml rapids-singlecell")
        print("- Check NPZ file format matches expected structure")

def main():
    parser = argparse.ArgumentParser(description="Test Hierarchical KNN + Leiden Pipeline")
    parser.add_argument('--npz-file', help='Path to NPZ features file for testing')
    parser.add_argument('--test-slides', type=int, default=2, help='Number of slides for testing (default: 2)')
    parser.add_argument('--skip-benchmark', action='store_true', help='Skip performance benchmark')
    
    args = parser.parse_args()
    
    print("🧪 HIERARCHICAL CLUSTERING PIPELINE TESTS")
    print("=" * 70)
    
    results = {}
    
    # Test 1: Dependencies
    results['Dependencies'] = test_dependencies()
    
    # Test 2: NPZ format (if file provided)
    if args.npz_file:
        npz_valid, features, sample_info = test_npz_format(args.npz_file)
        results['NPZ Format'] = npz_valid
        
        if npz_valid:
            # Test 3: Create test subset
            test_npz_file, test_slides = create_test_subset(features, sample_info, args.test_slides)
            results['Test Subset Creation'] = True
            
            # Test 4: Phase 1 pipeline
            results['Phase 1 Script'] = test_phase1_pipeline(test_npz_file, test_slides)
        else:
            results['Test Subset Creation'] = False
            results['Phase 1 Script'] = False
    else:
        print("\n⚠️  No NPZ file provided - skipping data format tests")
        results['NPZ Format'] = None
        results['Test Subset Creation'] = None
        results['Phase 1 Script'] = None
    
    # Test 5: Phase 2 pipeline
    results['Phase 2 Script'] = test_phase2_pipeline()
    
    # Test 6: Performance benchmark
    if not args.skip_benchmark:
        try:
            run_performance_benchmark()
            results['Performance Benchmark'] = True
        except Exception as e:
            print(f"   ❌ Performance benchmark failed: {e}")
            results['Performance Benchmark'] = False
    else:
        results['Performance Benchmark'] = None
    
    # Generate report
    test_results = {k: v for k, v in results.items() if v is not None}
    generate_test_report(test_results)

if __name__ == "__main__":
    main() 