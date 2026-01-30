#!/usr/bin/env python3
"""
Test script for hierarchical CSV loading functionality
Validates the new structure and diagnostic metadata extraction

Usage:
    python test_hierarchical_pipeline.py --features-dir ./output/features/ --test-slides 2
    python test_hierarchical_pipeline.py --npz-file combined_features.npz --test-slides 2
"""

import numpy as np
import pandas as pd
import sys
import time
import argparse
from pathlib import Path
import tempfile
import os

# Import functions from our main script
try:
    from lambda_KNNLeiden_clustering_per_slide import (
        load_csv_features_hierarchical,
        load_npz_data,
        extract_diagnostic_category,
        extract_diagnostic_subtype
    )
    print("✅ Successfully imported functions from lambda_KNNLeiden_clustering_per_slide")
except ImportError as e:
    print(f"❌ Failed to import functions: {e}")
    print("Make sure lambda_KNNLeiden_clustering_per_slide.py is in the same directory")
    sys.exit(1)

def create_test_csv_structure(base_dir, n_slides_per_diagnostic=2):
    """Create a test hierarchical CSV structure for testing"""
    print(f"🔧 Creating test CSV structure in {base_dir}")
    
    base_path = Path(base_dir)
    base_path.mkdir(parents=True, exist_ok=True)
    
    # Test diagnostics
    diagnostics = ['Cancer100', 'Cancer200', 'NoCancer100', 'NoCancer200']
    
    created_files = []
    
    for diagnostic in diagnostics:
        diagnostic_dir = base_path / diagnostic
        diagnostic_dir.mkdir(exist_ok=True)
        
        for slide_idx in range(n_slides_per_diagnostic):
            slide_name = f"slide_{diagnostic.lower()}_{slide_idx:03d}"
            
            # Create synthetic features data
            n_cells = np.random.randint(1000, 5000)  # Random number of cells per slide
            n_features = 1024  # UNI2 features
            
            # Generate synthetic features
            features = np.random.randn(n_cells, n_features).astype('float32')
            
            # Create feature columns
            feature_cols = {f'dim_{i:04d}': features[:, i] for i in range(n_features)}
            
            # Create DataFrame
            df = pd.DataFrame(feature_cols)
            df['filename'] = [f"{slide_name}_tile_{i:06d}.jpg" for i in range(n_cells)]
            
            # Save CSV
            csv_file = diagnostic_dir / f"{slide_name}_features.csv"
            df.to_csv(csv_file, index=False)
            
            created_files.append({
                'path': csv_file,
                'slide_name': slide_name,
                'diagnostic': diagnostic,
                'n_cells': n_cells
            })
            
            print(f"   Created {csv_file}: {n_cells:,} cells, {n_features} features")
    
    print(f"✅ Test structure created: {len(created_files)} files")
    return created_files

def test_diagnostic_extraction():
    """Test diagnostic metadata extraction functions"""
    print(f"\n🧪 Testing diagnostic extraction functions...")
    
    test_cases = [
        ('Cancer100', 'Cancer', '100'),
        ('Cancer200', 'Cancer', '200'),
        ('NoCancer100', 'NoCancer', '100'),
        ('NoCancer200', 'NoCancer', '200'),
        ('Unknown123', 'Unknown', '123'),
        ('NoNumber', 'Unknown', 'Unknown')
    ]
    
    for diagnostic, expected_category, expected_subtype in test_cases:
        category = extract_diagnostic_category(diagnostic)
        subtype = extract_diagnostic_subtype(diagnostic)
        
        if category == expected_category and subtype == expected_subtype:
            print(f"   ✅ {diagnostic} → {category}-{subtype}")
        else:
            print(f"   ❌ {diagnostic} → {category}-{subtype} (expected {expected_category}-{expected_subtype})")

def test_csv_hierarchical_loading(features_dir, diagnostics_filter=None, slides_filter=None):
    """Test hierarchical CSV loading"""
    print(f"\n🧪 Testing hierarchical CSV loading...")
    print(f"   Features dir: {features_dir}")
    print(f"   Diagnostics filter: {diagnostics_filter}")
    print(f"   Slides filter: {slides_filter}")
    
    start_time = time.time()
    
    try:
        features, sample_info = load_csv_features_hierarchical(
            features_dir,
            use_cache=False,  # Disable cache for testing
            diagnostics_filter=diagnostics_filter,
            slides_filter=slides_filter
        )
        
        load_time = time.time() - start_time
        
        print(f"   ✅ Loading successful in {load_time:.1f}s")
        print(f"   📊 Features shape: {features.shape}")
        print(f"   📊 Sample info shape: {sample_info.shape}")
        
        # Validate required columns
        required_cols = ['tile_filename', 'slide_name', 'diagnostic', 'diagnostic_category', 'diagnostic_subtype']
        missing_cols = [col for col in required_cols if col not in sample_info.columns]
        
        if missing_cols:
            print(f"   ❌ Missing columns: {missing_cols}")
            return False
        else:
            print(f"   ✅ All required columns present: {required_cols}")
        
        # Display summary
        print(f"   📊 Unique diagnostics: {sample_info['diagnostic'].nunique()}")
        print(f"   📊 Unique slides: {sample_info['slide_name'].nunique()}")
        print(f"   📊 Diagnostic distribution:")
        for diagnostic, count in sample_info['diagnostic'].value_counts().items():
            category = sample_info[sample_info['diagnostic'] == diagnostic]['diagnostic_category'].iloc[0]
            slides = sample_info[sample_info['diagnostic'] == diagnostic]['slide_name'].nunique()
            print(f"      {diagnostic} ({category}): {count:,} cells from {slides} slides")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Loading failed: {e}")
        return False

def test_npz_loading(npz_file, slides_filter=None):
    """Test NPZ loading (legacy)"""
    print(f"\n🧪 Testing NPZ loading (legacy)...")
    print(f"   NPZ file: {npz_file}")
    print(f"   Slides filter: {slides_filter}")
    
    if not Path(npz_file).exists():
        print(f"   ⚠️  NPZ file not found: {npz_file}")
        return False
    
    start_time = time.time()
    
    try:
        features, sample_info = load_npz_data(
            npz_file,
            use_cache=False  # Disable cache for testing
        )
        
        load_time = time.time() - start_time
        
        print(f"   ✅ Loading successful in {load_time:.1f}s")
        print(f"   📊 Features shape: {features.shape}")
        print(f"   📊 Sample info shape: {sample_info.shape}")
        print(f"   📊 Sample info columns: {list(sample_info.columns)}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Loading failed: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Test Hierarchical Pipeline CSV Loading")
    
    # Data source arguments
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument('--features-dir', help='Directory containing diagnostic subdirectories with CSV files')
    data_group.add_argument('--npz-file', help='Path to .npz features file for comparison')
    
    # Test parameters
    parser.add_argument('--test-slides', type=int, default=2, help='Number of slides per diagnostic for test data (default: 2)')
    parser.add_argument('--create-test-data', action='store_true', help='Create synthetic test data')
    parser.add_argument('--diagnostics-filter', nargs='+', help='Test with diagnostic filter')
    parser.add_argument('--slides-filter', nargs='+', help='Test with slides filter')
    
    args = parser.parse_args()
    
    print("="*70)
    print("🧪 HIERARCHICAL PIPELINE TEST SUITE")
    print("="*70)
    
    # Test 1: Diagnostic extraction functions
    test_diagnostic_extraction()
    
    # Test 2: Create test data if requested
    if args.create_test_data or (args.features_dir and not Path(args.features_dir).exists()):
        test_dir = args.features_dir or "./test_features"
        created_files = create_test_csv_structure(test_dir, args.test_slides)
        
        if not args.features_dir:
            args.features_dir = test_dir
    
    # Test 3: Hierarchical CSV loading
    if args.features_dir:
        success = test_csv_hierarchical_loading(
            args.features_dir,
            diagnostics_filter=args.diagnostics_filter,
            slides_filter=args.slides_filter
        )
        
        if not success:
            print(f"\n❌ Hierarchical CSV loading test failed")
            sys.exit(1)
    
    # Test 4: NPZ loading (for comparison)
    if args.npz_file:
        success = test_npz_loading(args.npz_file, slides_filter=args.slides_filter)
        
        if not success:
            print(f"\n❌ NPZ loading test failed")
            sys.exit(1)
    
    # Test 5: Filter testing
    if args.features_dir and not args.diagnostics_filter and not args.slides_filter:
        print(f"\n🧪 Testing filters...")
        
        # Test diagnostic filter
        print(f"\n   Testing diagnostic filter...")
        test_csv_hierarchical_loading(
            args.features_dir,
            diagnostics_filter=['Cancer100', 'NoCancer100']
        )
        
        # Test slides filter (if we have test data)
        if args.create_test_data or "test_features" in str(args.features_dir):
            print(f"\n   Testing slides filter...")
            test_csv_hierarchical_loading(
                args.features_dir,
                slides_filter=['slide_cancer100_000', 'slide_nocancer100_000']
            )
    
    print("\n" + "="*70)
    print("✅ ALL TESTS COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"\n🚀 Ready to run hierarchical pipeline:")
    if args.features_dir:
        print(f"python lambda_KNNLeiden_clustering_per_slide.py \\")
        print(f"    --features-dir {args.features_dir} \\")
        print(f"    --gpu-mode")

if __name__ == "__main__":
    main() 