#!/usr/bin/env python3
"""
GPU-Optimized Data Preparation Functions

This module provides GPU-accelerated data preparation functions using cuDF
for maximum performance when combined with XGBoost GPU training.

Usage:
    from gpu_data_prep import prepare_slide_level_data_gpu
    
    # Prepare data on GPU
    X_gpu, y_gpu = prepare_slide_level_data_gpu(df)
"""

import numpy as np
import pandas as pd
import time

def check_cudf_availability():
    """Check if cuDF is available"""
    try:
        import cudf
        return True, cudf
    except ImportError:
        return False, None

def prepare_slide_level_data_gpu(df):
    """
    Prepare slide-level data using GPU acceleration with cuDF
    
    Args:
        df: pandas DataFrame with clustering results
        
    Returns:
        tuple: (X_gpu, y_gpu) where X_gpu is cuDF DataFrame and y_gpu is cuDF Series
    """
    print("🚀 Preparing slide-level data on GPU...")
    
    cudf_available, cudf = check_cudf_availability()
    
    if not cudf_available:
        print("⚠️  cuDF not available, falling back to CPU data preparation")
        return prepare_slide_level_data_cpu(df)
    
    try:
        start_time = time.time()
        
        # Convert pandas DataFrame to cuDF DataFrame
        print("📊 Converting pandas DataFrame to cuDF...")
        df_gpu = cudf.from_pandas(df)
        
        # Create pivot table on GPU
        print("🔄 Creating pivot table on GPU...")
        slide_level_counts_gpu = df_gpu.pivot_table(
            index='slide_name', 
            columns='global_cluster_id', 
            aggfunc='size', 
            fill_value=0
        )
        
        # Normalize to proportions on GPU
        print("📈 Computing proportions on GPU...")
        slide_level_proportions_gpu = slide_level_counts_gpu.div(
            slide_level_counts_gpu.sum(axis=1), axis=0
        )
        
        # Convert column names to strings for XGBoost compatibility
        slide_level_proportions_gpu.columns = [
            f"Cluster_{int(col)}" for col in slide_level_proportions_gpu.columns
        ]
        
        # Get diagnostics on GPU
        print("🏥 Extracting diagnostics on GPU...")
        slide_diagnostics_gpu = df_gpu.groupby('slide_name')['diagnostic_category'].first()
        
        # Align data
        X_gpu = slide_level_proportions_gpu
        y_gpu = (slide_diagnostics_gpu[X_gpu.index] == 'cancer').astype(int)
        
        prep_time = time.time() - start_time
        
        print(f"✅ GPU data preparation completed in {prep_time:.3f} seconds")
        print(f"📊 Prepared: {X_gpu.shape[0]} slides, {X_gpu.shape[1]} cluster features")
        
        return X_gpu, y_gpu
        
    except Exception as e:
        print(f"❌ GPU data preparation failed: {e}")
        print("🔄 Falling back to CPU data preparation...")
        return prepare_slide_level_data_cpu(df)

def prepare_slide_level_data_cpu(df):
    """
    Prepare slide-level data using CPU (pandas) - fallback method
    
    Args:
        df: pandas DataFrame with clustering results
        
    Returns:
        tuple: (X_cpu, y_cpu) where X_cpu is pandas DataFrame and y_cpu is pandas Series
    """
    print("💻 Preparing slide-level data on CPU...")
    
    start_time = time.time()
    
    # Create pivot table
    slide_level_counts = df.pivot_table(
        index='slide_name', 
        columns='global_cluster_id', 
        aggfunc='size', 
        fill_value=0
    )
    
    # Normalize to proportions
    slide_level_proportions = slide_level_counts.div(
        slide_level_counts.sum(axis=1), axis=0
    )
    
    # Convert column names to strings
    slide_level_proportions.columns = [
        f"Cluster_{int(col)}" for col in slide_level_proportions.columns
    ]
    
    # Get diagnostics
    slide_diagnostics = df.groupby('slide_name')['diagnostic_category'].first()
    
    # Align data
    X_cpu = slide_level_proportions
    y_cpu = (slide_diagnostics[X_cpu.index] == 'cancer').astype(int)
    
    prep_time = time.time() - start_time
    
    print(f"✅ CPU data preparation completed in {prep_time:.3f} seconds")
    print(f"📊 Prepared: {X_cpu.shape[0]} slides, {X_cpu.shape[1]} cluster features")
    
    return X_cpu, y_cpu

def benchmark_data_prep(df):
    """
    Benchmark GPU vs CPU data preparation performance
    
    Args:
        df: pandas DataFrame with clustering results
    """
    print("\n🏁 BENCHMARKING DATA PREPARATION")
    print("="*50)
    
    # Test CPU performance
    print("💻 Testing CPU data preparation...")
    cpu_start = time.time()
    X_cpu, y_cpu = prepare_slide_level_data_cpu(df)
    cpu_time = time.time() - cpu_start
    
    # Test GPU performance
    cudf_available, cudf = check_cudf_availability()
    if cudf_available:
        print("\n🚀 Testing GPU data preparation...")
        gpu_start = time.time()
        X_gpu, y_gpu = prepare_slide_level_data_gpu(df)
        gpu_time = time.time() - gpu_start
        
        # Calculate speedup
        speedup = cpu_time / gpu_time
        print(f"\n📊 DATA PREPARATION BENCHMARK RESULTS:")
        print(f"   CPU Time:  {cpu_time:.3f} seconds")
        print(f"   GPU Time:  {gpu_time:.3f} seconds")
        print(f"   Speedup:   {speedup:.1f}x faster with GPU")
        
        if speedup > 2:
            print("🎉 Excellent GPU acceleration for data preparation!")
        elif speedup > 1.2:
            print("👍 Good GPU acceleration for data preparation")
        else:
            print("⚠️  Limited GPU acceleration - CPU might be sufficient")
    else:
        print("⚠️  cuDF not available - skipping GPU benchmark")
        print(f"💻 CPU data preparation time: {cpu_time:.3f} seconds")

def optimize_xgboost_for_gpu_data(X_gpu, y_gpu):
    """
    Optimize XGBoost parameters specifically for GPU data
    
    Args:
        X_gpu: cuDF DataFrame with features
        y_gpu: cuDF Series with targets
        
    Returns:
        dict: Optimized XGBoost parameters
    """
    cudf_available, cudf = check_cudf_availability()
    
    if not cudf_available:
        return {
            'tree_method': 'hist',
            'use_label_encoder': False,
            'eval_metric': 'logloss',
            'random_state': 42,
            'n_estimators': 250,
            'learning_rate': 0.01,
            'max_depth': 4,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0
        }
    
    # GPU-optimized parameters
    return {
        'tree_method': 'gpu_hist',
        'gpu_id': 0,
        'use_label_encoder': False,
        'eval_metric': 'logloss',
        'random_state': 42,
        'n_estimators': 250,
        'learning_rate': 0.01,
        'max_depth': 4,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'predictor': 'gpu_predictor',
        'gpu_hist_dtype': 'float32'
    }

def print_gpu_data_prep_status():
    """Print status of GPU data preparation capabilities"""
    print("\n" + "="*60)
    print("GPU DATA PREPARATION STATUS")
    print("="*60)
    
    cudf_available, cudf = check_cudf_availability()
    
    if cudf_available:
        print("✅ cuDF available - GPU data preparation enabled")
        print("🚀 Expected benefits:")
        print("   • Faster pivot table operations")
        print("   • Faster normalization and aggregation")
        print("   • Reduced CPU-GPU data transfer")
        print("   • End-to-end GPU pipeline")
    else:
        print("❌ cuDF not available - using CPU data preparation")
        print("💡 To enable GPU data preparation:")
        print("   conda install -c conda-forge cudf")
        print("   OR")
        print("   pip install cudf-cu11  # for CUDA 11.x")
        print("   pip install cudf-cu12  # for CUDA 12.x")
    
    print("="*60)

if __name__ == "__main__":
    print("GPU Data Preparation Module")
    print_gpu_data_prep_status()
    
    # Test with sample data
    print("\n🧪 Testing with sample data...")
    
    # Create sample data
    np.random.seed(42)
    n_tiles = 10000
    n_slides = 100
    n_clusters = 50
    
    sample_data = {
        'slide_name': [f'slide_{i%n_slides}' for i in range(n_tiles)],
        'global_cluster_id': np.random.randint(0, n_clusters, n_tiles),
        'diagnostic_category': np.random.choice(['cancer', 'no_cancer'], n_tiles)
    }
    
    df_sample = pd.DataFrame(sample_data)
    
    # Benchmark
    benchmark_data_prep(df_sample)
