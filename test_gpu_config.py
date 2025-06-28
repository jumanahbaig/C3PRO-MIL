#!/usr/bin/env python3
"""
GPU MANDATORY Test Script - PANK Thesis Clustering
Strict validation - script will EXIT if GPU requirements not met

Copyright (c) 2024 Maxence PELLOUX
"""

import sys
import numpy as np
import time

def critical_exit(message):
    """Exit with critical error message"""
    print(f"\n🚨 CRITICAL ERROR: {message}")
    print("🛑 GPU REQUIREMENTS NOT MET - CANNOT PROCEED WITH 240 SLIDES")
    print("\n🔧 REQUIRED ACTIONS:")
    print("1. Install NVIDIA drivers")
    print("2. Install CUDA toolkit")
    print("3. Install RAPIDS cuML: conda install -c rapidsai cuml")
    print("4. Run: ./run_pipeline_05_clustering_analysis.sh --force-reinstall")
    sys.exit(1)

print("="*70)
print("🚨 GPU MANDATORY VALIDATION - PANK THESIS CLUSTERING")
print("⚠️  SCRIPT WILL EXIT IF GPU REQUIREMENTS NOT MET")
print("="*70)

def test_nvidia_gpu():
    """Test NVIDIA GPU hardware"""
    print("\n1. 🔍 NVIDIA GPU Hardware...")
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0 and result.stdout.strip():
            gpu_info = result.stdout.strip()
            print(f"   ✅ GPU DETECTED: {gpu_info}")
            
            # Check GPU memory
            memory_str = gpu_info.split(',')[1].strip()
            memory_mb = int(memory_str.split()[0])
            if memory_mb < 8000:
                critical_exit(f"GPU memory too low: {memory_mb}MB < 8GB required")
            print(f"   ✅ GPU memory sufficient: {memory_mb}MB")
            return True
        else:
            critical_exit("NVIDIA GPU not detected")
    except FileNotFoundError:
        critical_exit("nvidia-smi not found - install NVIDIA drivers")
    except Exception as e:
        critical_exit(f"GPU detection failed: {e}")

def test_cuda():
    """Test CUDA availability"""
    print("\n2. 🔍 CUDA Availability...")
    try:
        import torch
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            device_name = torch.cuda.get_device_name(0)
            print(f"   ✅ CUDA AVAILABLE: {device_count} device(s)")
            print(f"   ✅ Primary GPU: {device_name}")
            return True
        else:
            critical_exit("CUDA not available in PyTorch")
    except ImportError:
        critical_exit("PyTorch not installed")
    except Exception as e:
        critical_exit(f"CUDA test failed: {e}")

def test_cuml_gpu():
    """Test cuML GPU clustering - CRITICAL"""
    print("\n3. 🔍 cuML GPU Clustering (CRITICAL)...")
    try:
        from cuml.cluster import KMeans as cuKMeans
        print("   ✅ cuML imported successfully")
        
        # Test actual GPU clustering with performance benchmark
        print("   🧪 Testing GPU clustering performance...")
        np.random.seed(42)
        
        # Test with realistic data size
        test_data = np.random.randn(10000, 1024).astype(np.float32)  # 10K samples, 1024 features
        
        start_time = time.time()
        gpu_kmeans = cuKMeans(n_clusters=40, random_state=42)  # Test with k=40
        labels = gpu_kmeans.fit_predict(test_data)
        gpu_time = time.time() - start_time
        
        print(f"   ✅ GPU CLUSTERING WORKING: {gpu_time:.3f}s for 10K samples")
        print(f"   ✅ Clusters generated: {len(np.unique(labels))}")
        
        # Performance validation
        if gpu_time < 2.0:  # Should be very fast for 10K samples
            print(f"   ✅ GPU performance EXCELLENT (< 2s)")
        elif gpu_time < 5.0:
            print(f"   ⚠️  GPU performance acceptable ({gpu_time:.1f}s)")
        else:
            print(f"   ⚠️  GPU performance slower than expected ({gpu_time:.1f}s)")
            
        return True
        
    except ImportError:
        critical_exit("cuML not installed - RAPIDS package missing")
    except Exception as e:
        critical_exit(f"cuML GPU clustering failed: {e}")

def test_memory():
    """Test system memory"""
    print("\n4. 🔍 System Memory...")
    try:
        import psutil
        memory = psutil.virtual_memory()
        available_gb = memory.available / 1e9
        total_gb = memory.total / 1e9
        
        print(f"   📊 Total Memory: {total_gb:.1f} GB")
        print(f"   📊 Available Memory: {available_gb:.1f} GB")
        
        if available_gb < 50:
            print(f"   ⚠️  WARNING: Low memory ({available_gb:.1f} GB < 50 GB recommended)")
            print("   ⚠️  240 slides may require more memory")
        else:
            print(f"   ✅ SUFFICIENT MEMORY for 240 slides")
            
        return True
    except ImportError:
        critical_exit("psutil not available")
    except Exception as e:
        print(f"   ❌ Memory check failed: {e}")
        return False

def test_umap():
    """Test UMAP performance"""
    print("\n5. 🔍 UMAP Performance...")
    try:
        import umap
        print(f"   ✅ UMAP available: {umap.__version__}")
        
        # Quick UMAP test with realistic size
        np.random.seed(42)
        X_test = np.random.randn(5000, 100).astype(np.float32)
        reducer = umap.UMAP(n_components=3, random_state=42, verbose=False)
        
        start_time = time.time()
        embedding = reducer.fit_transform(X_test)
        umap_time = time.time() - start_time
        
        print(f"   ✅ UMAP test successful: {umap_time:.2f}s for 5K samples")
        
        if umap_time < 10:
            print("   ✅ UMAP performance good")
        else:
            print("   ⚠️  UMAP performance slower than expected")
            
        return True
    except ImportError:
        critical_exit("UMAP not available")
    except Exception as e:
        critical_exit(f"UMAP test failed: {e}")

def estimate_performance():
    """Estimate performance for 240 slides"""
    print("\n" + "="*70)
    print("🚀 PERFORMANCE ESTIMATION FOR 240 SLIDES")
    print("="*70)
    
    # Assumptions based on tests
    estimated_cells = 50_000_000  # ~50M cells for 240 slides
    umap_sample_size = 2_000_000  # 2M cells for UMAP
    
    print(f"📊 Estimated dataset: {estimated_cells:,} cells")
    print(f"📊 UMAP sampling: {umap_sample_size:,} cells")
    print(f"📊 K-means clusters: 40 (fixed)")
    
    print("\n⏱️  Estimated timing with GPU:")
    print("   • Loading features: 10-15 minutes")
    print("   • UMAP (2M samples): 15-20 minutes") 
    print("   • GPU K-means (k=40): 3-5 minutes")
    print("   • Visualizations: 2-3 minutes")
    print("   • 🚀 TOTAL: 30-45 minutes")
    
    print("\n💾 Estimated memory usage:")
    print("   • Peak memory: 80-150 GB")
    print("   • Recommended: 128+ GB RAM")

def main():
    """Run all GPU validation tests"""
    print("Starting GPU MANDATORY validation tests...\n")
    
    tests_passed = 0
    total_tests = 5
    
    # Run critical tests
    if test_nvidia_gpu():
        tests_passed += 1
    
    if test_cuda():
        tests_passed += 1
    
    if test_cuml_gpu():
        tests_passed += 1
    
    if test_memory():
        tests_passed += 1
    
    if test_umap():
        tests_passed += 1
    
    # Final validation
    print("\n" + "="*70)
    print("🎯 GPU VALIDATION SUMMARY")
    print("="*70)
    print(f"Tests passed: {tests_passed}/{total_tests}")
    
    if tests_passed == total_tests:
        print("✅ ALL GPU REQUIREMENTS SATISFIED")
        print("🚀 READY FOR 240 SLIDES CLUSTERING ANALYSIS")
        
        estimate_performance()
        
        print("\n🎯 NEXT STEPS:")
        print("1. ✅ GPU validation passed")
        print("2. 🚀 Run analysis: ./run_pipeline_05_clustering_analysis.sh --run-only")
        print("3. 📊 Monitor progress in real-time")
        
        return True
    else:
        print("❌ GPU VALIDATION FAILED")
        print("🛑 CANNOT PROCEED WITH 240 SLIDES")
        print("\n🔧 TROUBLESHOOTING:")
        print("1. Check NVIDIA drivers: nvidia-smi")
        print("2. Reinstall environment: ./run_pipeline_05_clustering_analysis.sh --force-reinstall")
        print("3. Verify GPU setup: ./run_pipeline_05_clustering_analysis.sh --test-gpu")
        
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 