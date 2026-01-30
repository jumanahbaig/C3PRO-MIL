#!/usr/bin/env python3
"""
Quick Data Check for Phase 1 Clustering
Verifies feature files before running full analysis
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

def check_features_data(features_dir):
    """Quick check of feature files"""
    features_dir = Path(features_dir)
    
    print(f"Checking features in: {features_dir}")
    print("=" * 60)
    
    # Find all feature CSV files
    feature_files = list(features_dir.glob("*_features.csv"))
    print(f"Found {len(feature_files)} feature files")
    
    if not feature_files:
        print("❌ No feature files found!")
        return False
    
    # Check a few files for structure
    total_cells = 0
    sample_files = feature_files[:5]  # Check first 5 files
    
    print("\nSample file analysis:")
    for i, file_path in enumerate(sample_files):
        try:
            df = pd.read_csv(file_path)
            n_rows, n_cols = df.shape
            total_cells += n_rows
            
            # Check for filename column
            has_filename = 'filename' in df.columns
            
            print(f"  {i+1}. {file_path.name}")
            print(f"      Shape: {n_rows} cells, {n_cols} columns")
            print(f"      Has filename column: {has_filename}")
            
            # Show first few column names
            if n_cols > 10:
                cols_preview = list(df.columns[:5]) + ['...'] + list(df.columns[-3:])
            else:
                cols_preview = list(df.columns)
            print(f"      Columns: {cols_preview}")
            
        except Exception as e:
            print(f"  ❌ Error reading {file_path.name}: {e}")
    
    # Estimate total dataset size
    avg_cells_per_file = total_cells / len(sample_files)
    estimated_total_cells = avg_cells_per_file * len(feature_files)
    
    print(f"\nDataset overview:")
    print(f"  Total feature files: {len(feature_files)}")
    print(f"  Average cells per file: {avg_cells_per_file:.0f}")
    print(f"  Estimated total cells: {estimated_total_cells:.0f}")
    print(f"  Estimated memory usage: {estimated_total_cells * 1536 * 8 / 1e9:.1f} GB")
    
    # Check if we need sampling
    if estimated_total_cells > 500000:
        print(f"  ⚠️  Large dataset - sampling will be used for analysis")
    else:
        print(f"  ✅ Dataset size manageable")
    
    return True

def main():
    features_dir = "/u/trinhvq/Documents/maxencepelloux/HE/THESIS_PANK_DEV/output/features/QuPath_MP_PDAC100"
    
    success = check_features_data(features_dir)
    
    if success:
        print("\n✅ Data check completed successfully!")
        print("Ready to run: python 05_clustering_analysis_phase1.py")
    else:
        print("\n❌ Data check failed!")
        sys.exit(1)

if __name__ == "__main__":
    main() 