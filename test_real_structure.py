#!/usr/bin/env python3
"""
Quick test for real data structure validation
Tests the updated hierarchical CSV loading with real file structure

Usage:
    python test_real_structure.py --features-dir ./output/features/
    python test_real_structure.py --features-dir ./output/features/ --diagnostics Cancer100
    python test_real_structure.py --features-dir ./output/features/ --slides-subset 22HI050183-1-A02-1
"""

import sys
import time
import argparse
from pathlib import Path

# Import functions from our main script
try:
    from lambda_KNNLeiden_clustering_per_slide import (
        load_csv_features_hierarchical,
        extract_diagnostic_category,
        extract_diagnostic_subtype
    )
    print("✅ Successfully imported functions")
except ImportError as e:
    print(f"❌ Failed to import functions: {e}")
    sys.exit(1)

def test_real_structure_scan(features_dir):
    """Test scanning the real data structure"""
    print(f"🔍 Scanning real data structure: {features_dir}")
    
    features_path = Path(features_dir)
    if not features_path.exists():
        print(f"❌ Directory not found: {features_dir}")
        return False
    
    # Scan diagnostics
    diagnostics = []
    total_files = 0
    
    for diagnostic_dir in features_path.iterdir():
        if diagnostic_dir.is_dir():
            diagnostic_name = diagnostic_dir.name
            csv_files = list(diagnostic_dir.glob("*.csv"))
            
            diagnostics.append({
                'name': diagnostic_name,
                'category': extract_diagnostic_category(diagnostic_name),
                'subtype': extract_diagnostic_subtype(diagnostic_name),
                'csv_count': len(csv_files),
                'sample_files': [f.name for f in csv_files[:3]]  # First 3 files as samples
            })
            total_files += len(csv_files)
    
    print(f"📊 Found {len(diagnostics)} diagnostic directories:")
    for diag in diagnostics:
        print(f"   • {diag['name']} ({diag['category']}-{diag['subtype']}): {diag['csv_count']} files")
        print(f"     Sample files: {', '.join(diag['sample_files'])}")
    
    print(f"📊 Total CSV files: {total_files}")
    
    return diagnostics

def test_single_csv_loading(features_dir):
    """Test loading a single CSV file to validate format"""
    print(f"\n🧪 Testing single CSV file loading...")
    
    features_path = Path(features_dir)
    
    # Find first CSV file
    first_csv = None
    for diagnostic_dir in features_path.iterdir():
        if diagnostic_dir.is_dir():
            csv_files = list(diagnostic_dir.glob("*.csv"))
            if csv_files:
                first_csv = csv_files[0]
                diagnostic_name = diagnostic_dir.name
                break
    
    if not first_csv:
        print(f"❌ No CSV files found")
        return False
    
    print(f"📁 Testing file: {first_csv}")
    
    try:
        import pandas as pd
        df = pd.read_csv(first_csv)
        
        print(f"   ✅ CSV loaded successfully")
        print(f"   📊 Shape: {df.shape}")
        print(f"   📊 Columns: {len(df.columns)}")
        
        # Check for feature columns
        feature_cols = [col for col in df.columns if col.startswith('dim_')]
        print(f"   📊 Feature columns (dim_*): {len(feature_cols)}")
        
        # Check for filename column
        if 'filename' in df.columns:
            print(f"   ✅ 'filename' column found")
            print(f"   📊 Sample filenames: {df['filename'].head(3).tolist()}")
        else:
            print(f"   ⚠️  No 'filename' column - will generate tile names")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Failed to load CSV: {e}")
        return False

def test_hierarchical_loading_quick(features_dir, diagnostics_filter=None, slides_filter=None):
    """Test hierarchical loading with minimal data"""
    print(f"\n🧪 Testing hierarchical loading...")
    
    if slides_filter:
        print(f"   🎯 Testing with slides filter: {slides_filter}")
    elif diagnostics_filter:
        print(f"   🎯 Testing with diagnostics filter: {diagnostics_filter}")
    else:
        print(f"   🎯 Testing scan-only mode (no loading)")
    
    start_time = time.time()
    
    try:
        # For quick test, let's just validate the scan works
        features_path = Path(features_dir)
        csv_files = []
        
        for diagnostic_dir in features_path.iterdir():
            if diagnostic_dir.is_dir():
                diagnostic_name = diagnostic_dir.name
                
                # Apply diagnostic filter
                if diagnostics_filter and diagnostic_name not in diagnostics_filter:
                    continue
                
                for csv_file in diagnostic_dir.glob("*.csv"):
                    slide_name = csv_file.stem
                    
                    # Apply slides filter
                    if slides_filter and slide_name not in slides_filter:
                        continue
                    
                    csv_files.append({
                        'path': csv_file,
                        'slide_name': slide_name,
                        'diagnostic': diagnostic_name,
                        'diagnostic_category': extract_diagnostic_category(diagnostic_name),
                        'diagnostic_subtype': extract_diagnostic_subtype(diagnostic_name)
                    })
        
        scan_time = time.time() - start_time
        
        print(f"   ✅ Scan completed in {scan_time:.1f}s")
        print(f"   📊 Files found: {len(csv_files)}")
        
        # Show sample files
        for i, csv_info in enumerate(csv_files[:5]):
            print(f"      [{i+1}] {csv_info['diagnostic']}/{csv_info['slide_name']}.csv")
        
        if len(csv_files) > 5:
            print(f"      ... and {len(csv_files) - 5} more files")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Scan failed: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Test Real Data Structure")
    parser.add_argument('--features-dir', required=True, help='Real features directory')
    parser.add_argument('--diagnostics', nargs='+', help='Test specific diagnostics')
    parser.add_argument('--slides-subset', nargs='+', help='Test specific slides')
    parser.add_argument('--full-load', action='store_true', help='Perform full data loading test (may take time)')
    
    args = parser.parse_args()
    
    print("="*70)
    print("🧪 REAL DATA STRUCTURE VALIDATION")
    print("="*70)
    print(f"Features directory: {args.features_dir}")
    if args.diagnostics:
        print(f"Diagnostics filter: {args.diagnostics}")
    if args.slides_subset:
        print(f"Slides filter: {args.slides_subset}")
    print("="*70)
    
    # Test 1: Structure scan
    diagnostics = test_real_structure_scan(args.features_dir)
    if not diagnostics:
        print(f"❌ Structure scan failed")
        sys.exit(1)
    
    # Test 2: Single CSV loading
    success = test_single_csv_loading(args.features_dir)
    if not success:
        print(f"❌ Single CSV test failed")
        sys.exit(1)
    
    # Test 3: Hierarchical loading (quick scan)
    success = test_hierarchical_loading_quick(
        args.features_dir,
        diagnostics_filter=args.diagnostics,
        slides_filter=args.slides_subset
    )
    if not success:
        print(f"❌ Hierarchical loading test failed")
        sys.exit(1)
    
    # Test 4: Full loading (optional)
    if args.full_load:
        print(f"\n🧪 Full loading test...")
        print(f"⚠️  This may take several minutes for large datasets")
        
        try:
            features, sample_info = load_csv_features_hierarchical(
                args.features_dir,
                use_cache=False,
                diagnostics_filter=args.diagnostics,
                slides_filter=args.slides_subset
            )
            
            print(f"   ✅ Full loading successful!")
            print(f"   📊 Final shape: {features.shape}")
            print(f"   📊 Sample info: {sample_info.shape}")
            
        except Exception as e:
            print(f"   ❌ Full loading failed: {e}")
            sys.exit(1)
    else:
        print(f"\n💡 To test full loading: --full-load")
    
    print("\n" + "="*70)
    print("✅ ALL TESTS PASSED - READY FOR REAL DATA!")
    print("="*70)
    
    # Show example commands
    print(f"\n🚀 Example commands for your data:")
    print(f"# Process all diagnostics:")
    print(f"python lambda_KNNLeiden_clustering_per_slide.py \\")
    print(f"    --features-dir {args.features_dir} \\")
    print(f"    --gpu-mode")
    
    if len(diagnostics) > 1:
        example_diagnostics = [d['name'] for d in diagnostics[:2]]
        print(f"\n# Process specific diagnostics:")
        print(f"python lambda_KNNLeiden_clustering_per_slide.py \\")
        print(f"    --features-dir {args.features_dir} \\")
        print(f"    --diagnostics {' '.join(example_diagnostics)} \\")
        print(f"    --gpu-mode")
    
    if any(d['csv_count'] > 0 for d in diagnostics):
        # Find first diagnostic with files and get first slide name
        for diag in diagnostics:
            if diag['csv_count'] > 0:
                example_slide = diag['sample_files'][0].replace('.csv', '')
                print(f"\n# Process specific slides:")
                print(f"python lambda_KNNLeiden_clustering_per_slide.py \\")
                print(f"    --features-dir {args.features_dir} \\")
                print(f"    --slides-subset {example_slide} \\")
                print(f"    --gpu-mode")
                break

if __name__ == "__main__":
    main() 