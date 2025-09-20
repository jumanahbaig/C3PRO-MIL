#!/usr/bin/env python3
"""
GPU Configuration Test Script

This script tests GPU availability and XGBoost GPU support for the diagnosis statistics analysis.
Run this script to verify your GPU setup before running the main analysis.

Usage:
    python test_gpu_config.py
"""

import sys
import subprocess
import time
import numpy as np

def check_nvidia_smi():
    """Check if nvidia-smi is available and get GPU info"""
    print("🔍 Checking NVIDIA GPU availability...")
    
    try:
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("✅ nvidia-smi command successful")
            
            # Parse GPU information
            lines = result.stdout.split('\n')
            gpu_found = False
            
            for i, line in enumerate(lines):
                if 'GeForce' in line or 'Quadro' in line or 'Tesla' in line or 'RTX' in line or 'GTX' in line:
                    gpu_found = True
                    print(f"🎮 GPU detected: {line.strip()}")
                    
                if 'MiB' in line and 'Memory' in line:
                    memory_info = line.split('|')[2].strip() if '|' in line else line.strip()
                    print(f"💾 GPU Memory: {memory_info}")
            
            if not gpu_found:
                print("⚠️  No NVIDIA GPU detected in nvidia-smi output")
                return False
            
            return True
        else:
            print(f"❌ nvidia-smi failed with return code: {result.returncode}")
            print(f"Error output: {result.stderr}")
            return False
            
    except FileNotFoundError:
        print("❌ nvidia-smi command not found")
        print("💡 Make sure NVIDIA drivers are installed")
        return False
    except subprocess.TimeoutExpired:
        print("❌ nvidia-smi command timed out")
        return False
    except Exception as e:
        print(f"❌ Error running nvidia-smi: {e}")
        return False

def test_xgboost_gpu():
    """Test XGBoost GPU support with modern syntax"""
    print("\n🔍 Testing XGBoost GPU support (modern syntax)...")
    
    try:
        import xgboost as xgb
        print(f"✅ XGBoost version: {xgb.__version__}")
        
        # Test GPU support with modern syntax
        try:
            print("🧪 Testing XGBoost GPU training (modern syntax)...")
            
            # Create test data
            np.random.seed(42)
            X_test = np.random.rand(1000, 10).astype(np.float32)
            y_test = np.random.randint(0, 2, 1000)
            
            # Test GPU model (modern syntax)
            start_time = time.time()
            model_gpu = xgb.XGBClassifier(
                tree_method='hist',  # Modern syntax
                device='cuda',       # Specify GPU device
                n_estimators=100,
                random_state=42,
                enable_categorical=False
            )
            
            model_gpu.fit(X_test, y_test)
            gpu_time = time.time() - start_time
            
            # Test predictions
            predictions = model_gpu.predict(X_test[:10])
            print(f"✅ GPU training successful in {gpu_time:.3f} seconds")
            print(f"✅ GPU predictions working: {predictions[:5]}")
            
            return True
            
        except Exception as e:
            print(f"❌ XGBoost GPU test failed: {e}")
            print("💡 Try reinstalling XGBoost with GPU support:")
            print("   conda install -c conda-forge py-xgboost-gpu")
            return False
            
    except ImportError:
        print("❌ XGBoost not installed")
        print("💡 Install with: pip install xgboost")
        return False

def test_cudf():
    """Test cuDF availability"""
    print("\n🔍 Testing cuDF availability...")
    
    try:
        import cudf
        print("✅ cuDF available")
        
        # Test cuDF functionality
        df = cudf.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
        result = df.sum()
        print("✅ cuDF functionality working!")
        return True
    except ImportError:
        print("❌ cuDF not available")
        print("💡 Install with: conda install -c conda-forge cudf")
        return False

def benchmark_gpu_vs_cpu():
    """Benchmark GPU vs CPU performance"""
    print("\n🏁 Running GPU vs CPU benchmark...")
    
    try:
        import xgboost as xgb
        
        # Create larger test dataset
        print("📊 Creating test dataset (10,000 samples, 50 features)...")
        np.random.seed(42)
        X_test = np.random.rand(10000, 50).astype(np.float32)
        y_test = np.random.randint(0, 2, 10000)
        
        # Test GPU performance
        gpu_available = False
        try:
            print("🚀 Testing GPU performance...")
            start_time = time.time()
            
            model_gpu = xgb.XGBClassifier(
                tree_method='hist',
                device='cuda',
                n_estimators=200,
                random_state=42,
                enable_categorical=False
            )
            
            model_gpu.fit(X_test, y_test)
            gpu_time = time.time() - start_time
            gpu_available = True
            
            print(f"✅ GPU training completed in {gpu_time:.3f} seconds")
            
        except Exception as e:
            print(f"❌ GPU benchmark failed: {e}")
        
        # Test CPU performance
        print("💻 Testing CPU performance...")
        start_time = time.time()
        
        model_cpu = xgb.XGBClassifier(
            tree_method='hist',
            device='cpu',
            n_estimators=200,
            random_state=42
        )
        
        model_cpu.fit(X_test, y_test)
        cpu_time = time.time() - start_time
        
        print(f"✅ CPU training completed in {cpu_time:.3f} seconds")
        
        # Calculate speedup
        if gpu_available:
            speedup = cpu_time / gpu_time
            print(f"\n🚀 PERFORMANCE COMPARISON:")
            print(f"   GPU Time:  {gpu_time:.3f} seconds")
            print(f"   CPU Time:  {cpu_time:.3f} seconds")
            print(f"   Speedup:   {speedup:.1f}x faster with GPU")
            
            if speedup > 5:
                print("🎉 Excellent GPU acceleration!")
            elif speedup > 2:
                print("👍 Good GPU acceleration")
            else:
                print("⚠️  Limited GPU acceleration - check configuration")
        
        return gpu_available
        
    except Exception as e:
        print(f"❌ Benchmark failed: {e}")
        return False

def main():
    """Main test function"""
    print("="*70)
    print("🔧 GPU CONFIGURATION TEST")
    print("="*70)
    print("This script will test your GPU setup for XGBoost acceleration.")
    print("Run this before using the diagnosis statistics analysis script.\n")
    
    # Run all tests
    tests = [
        ("NVIDIA GPU Detection", check_nvidia_smi),
        ("XGBoost GPU Support (Modern)", test_xgboost_gpu),
        ("cuDF Availability", test_cudf),
        ("GPU vs CPU Benchmark", benchmark_gpu_vs_cpu)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"❌ {test_name} failed with error: {e}")
            results[test_name] = False
    
    # Summary
    print("\n" + "="*70)
    print("📋 TEST SUMMARY")
    print("="*70)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
    
    # Overall recommendation
    print("\n💡 RECOMMENDATIONS:")
    
    if results.get("XGBoost GPU Support (Modern)", False):
        print("🎉 Your GPU setup is ready! You can run the analysis with GPU acceleration.")
        print("   Expected performance boost: 10x-50x faster training")
    elif results.get("NVIDIA GPU Detection", False):
        print("🔧 GPU detected but XGBoost GPU support not working.")
        print("   Try: conda install -c conda-forge py-xgboost-gpu")
    else:
        print("⚠️  No GPU detected. The analysis will run on CPU.")
        print("   Consider installing NVIDIA drivers and CUDA toolkit.")
    
    if not results.get("cuDF Availability", False):
        print("📊 Install cuDF for GPU data preparation: conda install -c conda-forge cudf")
    
    print("\n🚀 MODERN XGBOOST GPU SYNTAX:")
    print("   tree_method='hist' + device='cuda'")
    print("   (No more tree_method='gpu_hist')")
    
    print("\n" + "="*70)

if __name__ == "__main__":
    main()
