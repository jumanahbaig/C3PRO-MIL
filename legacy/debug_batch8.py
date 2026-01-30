#!/usr/bin/env python3
"""
Debug Script: Isolate and Test Batch 8 Data
Test if the data in batch 8 (cells 175,000-200,000) is causing the ARPACK failure
"""

import numpy as np
import pandas as pd
import sys
import time
import json
import gc
from pathlib import Path
from scipy.sparse import csr_matrix

# Import requirements
try:
    import snapatac2 as snap
    import scanpy as sc
    print("✅ SnapATAC2 and Scanpy loaded successfully")
except ImportError as e:
    print(f"❌ Import error: {e}")
    sys.exit(1)

def load_phase1_results_minimal(phase1_dir):
    """Minimal Phase 1 loading for debugging"""
    print(f"📂 Loading Phase 1 results from {phase1_dir}")
    
    phase1_path = Path(phase1_dir)
    
    # Load global sampled tiles index
    global_index_file = phase1_path / 'sampled_tiles_index.csv'
    if global_index_file.exists():
        print(f"   📊 Loading global tiles index...")
        global_tiles_df = pd.read_csv(global_index_file)
        print(f"   ✅ Global index loaded: {len(global_tiles_df):,} tiles")
        
        # Load features for each tile (simplified)
        all_features = []
        all_metadata = []
        
        # Group by slide for efficient loading  
        slides_data = global_tiles_df.groupby(['slide_name', 'cluster_id'])
        
        print(f"   📦 Loading features from slide clusters...")
        for group_idx, ((slide_name, cluster_id), group_df) in enumerate(slides_data):
            if group_idx % 10 == 0:
                print(f"      Progress: {group_idx}/{len(slides_data)} groups")
            
            # Load cluster data
            cluster_dir = phase1_path / slide_name / f"cluster_{cluster_id:03d}"
            cluster_npz = cluster_dir / 'cluster_data.npz'
            
            if cluster_npz.exists():
                try:
                    cluster_data = np.load(cluster_npz, allow_pickle=True)
                    cluster_features = cluster_data['features']
                    cluster_info_raw = cluster_data['sample_info']
                    
                    # Convert to DataFrame
                    if isinstance(cluster_info_raw, np.ndarray):
                        cluster_info = pd.DataFrame(cluster_info_raw.tolist() if cluster_info_raw.ndim > 0 else cluster_info_raw.item())
                    else:
                        cluster_info = pd.DataFrame(cluster_info_raw)
                    
                    # Add global metadata
                    cluster_info['slide_name'] = slide_name
                    cluster_info['phase1_cluster_id'] = cluster_id
                    
                    all_features.append(cluster_features)
                    all_metadata.append(cluster_info)
                    
                except Exception as e:
                    print(f"      ⚠️  Failed to load {cluster_npz}: {e}")
                    continue
        
        if all_features:
            combined_features = np.vstack(all_features)
            combined_metadata = pd.concat(all_metadata, ignore_index=True)
            
            print(f"   ✅ Features loaded: {combined_features.shape}")
            return combined_features, combined_metadata
        else:
            print(f"   ❌ No features loaded")
            sys.exit(1)
    else:
        print(f"   ❌ Global index file not found")
        sys.exit(1)

def test_batch_isolation(features, metadata, batch_start, batch_end, batch_name="TEST"):
    """Test spectral embedding on a specific batch of data"""
    print(f"\n🔬 ISOLATION TEST: {batch_name}")
    print(f"   Testing cells {batch_start:,} to {batch_end:,}")
    
    # Extract batch data
    batch_features = features[batch_start:batch_end, :]
    batch_metadata = metadata.iloc[batch_start:batch_end]
    
    print(f"   📊 Batch shape: {batch_features.shape}")
    
    try:
        # Create AnnData object
        if hasattr(batch_features, 'toarray'):
            features_dense = batch_features.toarray()
        else:
            features_dense = np.array(batch_features)
        
        features_dense = np.ascontiguousarray(features_dense, dtype=np.float64)
        adata_test = sc.AnnData(X=features_dense, dtype=np.float64)
        adata_test.X = csr_matrix(adata_test.X)
        
        print(f"   ✅ AnnData created: {adata_test.n_obs} cells, {adata_test.n_vars} features")
        
        # Data quality checks
        print(f"   🔍 Running data quality checks...")
        
        # Check for NaN/Inf
        if hasattr(adata_test.X, 'toarray'):
            data_dense = adata_test.X.toarray()
        else:
            data_dense = adata_test.X
        
        nan_count = np.sum(~np.isfinite(data_dense))
        if nan_count > 0:
            print(f"   ⚠️  Found {nan_count} NaN/Inf values in batch data")
        else:
            print(f"   ✅ No NaN/Inf values found")
        
        # Check for zero variance features
        variances = np.var(data_dense, axis=0)
        zero_var = np.sum(variances == 0)
        if zero_var > 0:
            print(f"   ⚠️  Found {zero_var} features with zero variance")
        else:
            print(f"   ✅ All features have non-zero variance")
        
        # Feature selection
        print(f"   📊 Running feature selection (1000 features)...")
        snap.pp.select_features(adata_test, n_features=1000)
        
        # Test spectral embedding
        print(f"   🚀 Testing spectral embedding...")
        start_time = time.time()
        
        snap.tl.spectral(adata_test, n_comps=50, random_state=42)
        
        elapsed = time.time() - start_time
        
        if 'X_spectral' in adata_test.obsm:
            spectral_shape = adata_test.obsm['X_spectral'].shape
            print(f"   ✅ ISOLATION TEST PASSED: Spectral embedding successful in {elapsed:.1f}s")
            print(f"   📊 Result shape: {spectral_shape}")
            return True
        else:
            print(f"   ❌ ISOLATION TEST FAILED: No spectral embedding found")
            return False
            
    except Exception as e:
        print(f"   ❌ ISOLATION TEST FAILED: {e}")
        return False

def main():
    print("="*70)
    print("BATCH 8 ISOLATION DIAGNOSTIC")
    print("="*70)
    
    # Load data
    phase1_dir = "./output/KNN_leiden_K80_R05"
    features, metadata = load_phase1_results_minimal(phase1_dir)
    
    print(f"📊 Total dataset: {features.shape[0]:,} cells, {features.shape[1]:,} features")
    
    # Test different batches
    batch_size = 25000
    
    # Test successful batches first (as control)
    print(f"\n🧪 CONTROL TESTS (should pass)")
    test_batch_isolation(features, metadata, 0, batch_size, "BATCH 1 (control)")
    test_batch_isolation(features, metadata, batch_size, 2*batch_size, "BATCH 2 (control)")
    
    # Test the problematic batch 8
    print(f"\n🎯 TARGET TEST (problematic batch)")
    batch_8_start = 7 * batch_size  # 175,000
    batch_8_end = 8 * batch_size    # 200,000
    
    success = test_batch_isolation(features, metadata, batch_8_start, batch_8_end, "BATCH 8 (problematic)")
    
    if success:
        print(f"\n✅ CONCLUSION: Batch 8 data is NOT the problem")
        print(f"   The issue is likely cumulative memory or state problems")
    else:
        print(f"\n❌ CONCLUSION: Batch 8 data IS the problem")
        print(f"   The specific data in cells {batch_8_start:,}-{batch_8_end:,} causes ARPACK failure")
        
        # Additional diagnostics for batch 8
        print(f"\n🔍 DETAILED ANALYSIS OF BATCH 8")
        batch_8_features = features[batch_8_start:batch_8_end, :]
        batch_8_metadata = metadata.iloc[batch_8_start:batch_8_end]
        
        print(f"   Slides represented: {batch_8_metadata['slide_name'].nunique()}")
        print(f"   Slide distribution:")
        slide_counts = batch_8_metadata['slide_name'].value_counts()
        for slide, count in slide_counts.head(10).items():
            print(f"      {slide}: {count} cells")
    
    print("="*70)

if __name__ == "__main__":
    main()
