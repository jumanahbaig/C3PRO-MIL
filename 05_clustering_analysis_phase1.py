#!/usr/bin/env python3
"""
Phase 1: Clustering Analysis - GPU REQUIRED (k=40 Fixed)
Optimized for 240 slides dataset with MANDATORY GPU acceleration

⚠️  GPU ACCELERATION REQUIRED - SCRIPT WILL EXIT IF NO GPU AVAILABLE ⚠️

This script:
1. VALIDATES GPU setup (cuML + CUDA)
2. Combines all feature CSV files into a single matrix
3. Performs UMAP dimensionality reduction (GPU accelerated)
4. Applies K-means clustering with k=40 (GPU cuML)
5. Generates comprehensive visualizations

NEW: --combine-only option to stop after feature combination

Copyright (c) 2024 Maxence PELLOUX
"""

import pandas as pd
import numpy as np
import sys
# Imports for visualization - only needed for full pipeline
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False
    if "--combine-only" not in sys.argv:
        print("⚠️  Warning: matplotlib/seaborn not available - visualizations will be skipped")
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score
# GPU acceleration imports (with CPU fallbacks)
try:
    from cuml.manifold import UMAP as cuUMAP
    import cupy as cp
    GPU_UMAP_AVAILABLE = True
    print("✅ cuML UMAP GPU available")
except ImportError:
    from umap import UMAP
    GPU_UMAP_AVAILABLE = False
    print("⚠️  Using CPU UMAP (cuML not available)")
from pathlib import Path
import logging
import time
from tqdm import tqdm
import warnings
import pickle
import json
from datetime import datetime
import psutil
import os
import argparse
import re

warnings.filterwarnings("ignore")

# Fixed configuration for optimized pipeline
FIXED_K = 40  # Optimal k determined from previous analysis
UMAP_SAMPLE_SIZE = 2000000  # 2M cells for UMAP (good balance speed/quality)

# =============================================================================
# GPU VALIDATION - MANDATORY FOR EXECUTION (can be skipped for combine-only)
# =============================================================================

def validate_gpu_setup(skip_for_combine_only=False):
    """
    Strict GPU validation - EXIT if requirements not met
    Returns True only if ALL GPU requirements are satisfied
    Can be skipped for combine-only mode
    """
    if skip_for_combine_only:
        print("🔄 SKIPPING GPU validation for --combine-only mode")
        print("   (GPU validation will run before clustering if needed)")
        return True
        
    print("="*70)
    print("🔍 MANDATORY GPU VALIDATION - PANK THESIS CLUSTERING")
    print("="*70)
    
    validation_failed = False
    
    # Test 1: NVIDIA GPU Detection
    print("\n1. NVIDIA GPU Detection...")
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0 and result.stdout.strip():
            gpu_info = result.stdout.strip()
            print(f"   ✅ GPU DETECTED: {gpu_info}")
        else:
            print("   ❌ NVIDIA GPU NOT DETECTED")
            validation_failed = True
    except Exception as e:
        print(f"   ❌ GPU DETECTION FAILED: {e}")
        validation_failed = True
    
    # Test 2: CUDA Availability
    print("\n2. CUDA Availability...")
    try:
        import torch
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            device_name = torch.cuda.get_device_name(0)
            print(f"   ✅ CUDA AVAILABLE: {device_count} device(s)")
            print(f"   ✅ Primary GPU: {device_name}")
        else:
            print("   ❌ CUDA NOT AVAILABLE in PyTorch")
            validation_failed = True
    except ImportError:
        print("   ❌ PyTorch NOT INSTALLED")
        validation_failed = True
    except Exception as e:
        print(f"   ❌ CUDA TEST FAILED: {e}")
        validation_failed = True
    
    # Test 3: cuML GPU Clustering (CRITICAL)
    print("\n3. cuML GPU Clustering (CRITICAL)...")
    try:
        from cuml.cluster import KMeans as cuKMeans
        print("   ✅ cuML IMPORTED successfully")
        
        # Test actual GPU clustering
        print("   🧪 Testing GPU clustering with sample data...")
        np.random.seed(42)
        test_data = np.random.randn(1000, 100).astype(np.float32)
        
        start_time = time.time()
        gpu_kmeans = cuKMeans(n_clusters=5, random_state=42)
        labels = gpu_kmeans.fit_predict(test_data)
        gpu_time = time.time() - start_time
        
        print(f"   ✅ GPU CLUSTERING WORKING: {gpu_time:.3f}s for 1000 samples")
        print(f"   ✅ Clusters generated: {len(np.unique(labels))}")
        
    except ImportError:
        print("   ❌ cuML NOT INSTALLED - RAPIDS package missing")
        validation_failed = True
    except Exception as e:
        print(f"   ❌ cuML GPU CLUSTERING FAILED: {e}")
        validation_failed = True
    
    # Test 4: Memory Check
    print("\n4. Memory Availability...")
    try:
        memory = psutil.virtual_memory()
        available_gb = memory.available / 1e9
        total_gb = memory.total / 1e9
        
        print(f"   📊 Total Memory: {total_gb:.1f} GB")
        print(f"   📊 Available Memory: {available_gb:.1f} GB")
        
        if available_gb < 50:  # Minimum 50GB for 240 slides
            print(f"   ⚠️  WARNING: Low memory ({available_gb:.1f} GB < 50 GB recommended)")
        else:
            print(f"   ✅ SUFFICIENT MEMORY: {available_gb:.1f} GB available")
            
    except Exception as e:
        print(f"   ❌ MEMORY CHECK FAILED: {e}")
    
    # Final validation result
    print("\n" + "="*70)
    if validation_failed:
        print("❌ GPU VALIDATION FAILED - REQUIREMENTS NOT MET")
        print("="*70)
        print("\n🛠️  REQUIRED ACTIONS:")
        print("1. Install NVIDIA drivers + CUDA toolkit")
        print("2. Install RAPIDS cuML: conda install -c rapidsai cuml")
        print("3. Verify GPU: ./run_pipeline_05_clustering_analysis.sh --test-gpu")
        print("\n⚠️  SCRIPT EXECUTION STOPPED - GPU REQUIRED FOR 240 SLIDES")
        print("   CPU clustering would take 6+ hours vs 30 minutes with GPU")
        sys.exit(1)
    else:
        print("✅ ALL GPU REQUIREMENTS SATISFIED")
        print("="*70)
        print("🚀 Proceeding with GPU-accelerated clustering...")
        return True

# =============================================================================
# METADATA EXTRACTION UTILITIES
# =============================================================================

def extract_diagnostic_from_name(slide_name):
    """
    Extract diagnostic information from slide name or path
    Examples:
    - Cancer100 -> cancer
    - NoCancer100 -> no_cancer 
    - tiles_Cancer100 -> cancer
    - QuPath_MP_PDAC100 -> cancer (assuming PDAC is cancer)
    """
    slide_name_lower = slide_name.lower()
    
    # Remove common prefixes
    if slide_name_lower.startswith('tiles_'):
        slide_name_lower = slide_name_lower[6:]
    
    # Check for cancer indicators
    if 'cancer' in slide_name_lower and 'nocancer' not in slide_name_lower:
        return 'cancer'
    elif 'nocancer' in slide_name_lower:
        return 'no_cancer'
    elif 'pdac' in slide_name_lower:  # Pancreatic Ductal Adenocarcinoma
        return 'cancer'
    elif 'normal' in slide_name_lower or 'benign' in slide_name_lower:
        return 'no_cancer'
    elif 'malignant' in slide_name_lower or 'tumor' in slide_name_lower:
        return 'cancer'
    else:
        # Try to extract from numeric patterns like Cancer100, NoCancer100
        if 'cancer' in slide_name_lower:
            return 'cancer'
        else:
            return 'unknown'

def extract_coordinates_from_filename(filename):
    """
    Extract centroid coordinates from tile filename
    Format: cell_{centroidX}_{centroidY}_{counter}.jpg
    Example: cell_10000_22120_025127.jpg -> X=10000, Y=22120, counter=25127
    """
    # Get just the filename without path
    basename = os.path.basename(filename)
    
    # Extract coordinates using regex
    # Pattern: cell_{X}_{Y}_{counter}.jpg
    pattern = r'cell_(\d+)_(\d+)_(\d+)\.jpg'
    match = re.match(pattern, basename)
    
    if match:
        centroid_x = int(match.group(1))
        centroid_y = int(match.group(2))
        counter = int(match.group(3))
        
        return {
            'centroid_x': centroid_x,
            'centroid_y': centroid_y,
            'counter': counter
        }
    else:
        # Fallback: try to extract any numbers from filename
        numbers = re.findall(r'\d+', basename)
        if len(numbers) >= 3:
            return {
                'centroid_x': int(numbers[-3]) if len(numbers) >= 3 else -1,
                'centroid_y': int(numbers[-2]) if len(numbers) >= 2 else -1,
                'counter': int(numbers[-1]) if len(numbers) >= 1 else -1
            }
        else:
            return {
                'centroid_x': -1,
                'centroid_y': -1,
                'counter': -1
            }

# =============================================================================
# MAIN EXECUTION FUNCTIONS
# =============================================================================

def get_memory_usage():
    """Get current memory usage in GB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024 / 1024

def format_time(seconds):
    """Format seconds to readable time"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"

def print_header(text):
    print(f"\n{'='*60}")
    print(f"{text.center(60)}")
    print(f"{'='*60}\n")

def print_step(step_num, total_steps, title):
    print(f"[Step {step_num}/{total_steps}] {title}")

def print_summary(key, value):
    print(f"  • {key}: {value}")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('clustering_phase1.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class GPUClusteringAnalysis:
    """GPU-ONLY clustering analysis for large datasets (240 slides)"""
    
    def __init__(self, features_dir, output_dir="clustering_results_phase1", fixed_k=FIXED_K):
        print_header("GPU-ACCELERATED CLUSTERING ANALYSIS - k=40 FIXED")
        
        self.features_dir = Path(features_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Fixed configuration
        self.fixed_k = fixed_k
        
        # Results storage
        self.combined_features = None
        self.sample_info = None
        self.umap_embedding = None
        self.cluster_labels = None
        
        # Timing
        self.start_time = time.time()
        
        print_summary("Features directory", self.features_dir)
        print_summary("Output directory", self.output_dir)
        print_summary("Fixed k clusters", fixed_k)
        print_summary("GPU acceleration", "✅ VALIDATED & ACTIVE")
        print_summary("Expected time", "15-30 minutes for 240 slides")
        print_summary("Initial memory usage", f"{get_memory_usage():.1f} GB")
    
    def load_and_combine_features(self):
        """Load all feature CSV files and combine into single matrix"""
        print_step(1, 3, "Loading and Combining Feature Files")
        
        # Try to find *_features.csv files first, then fall back to *.csv
        feature_files = list(self.features_dir.glob("*_features.csv"))
        if not feature_files:
            print("No *_features.csv files found, looking for *.csv files...")
            feature_files = list(self.features_dir.glob("*.csv"))
        
        if not feature_files:
            raise ValueError(f"No CSV files found in {self.features_dir}")
        
        print(f"Found {len(feature_files)} feature files")
        
        all_features = []
        all_info = []
        total_cells = 0
        
        # Progress bar for file loading with detailed feedback
        successful_files = 0
        failed_files = 0
        
        print(f"\nLOADING {len(feature_files)} feature files...")
        print("Progress: [File#] [Status] [Cells] [Slide_name] [Memory_GB]")
        print("-" * 70)
        
        for i, file_path in enumerate(feature_files, 1):
            start_time = time.time()
            try:
                # Try multiple engines for robust CSV reading
                try:
                    df = pd.read_csv(file_path)
                    load_method = "C_engine"
                except pd.errors.ParserError:
                    try:
                        df = pd.read_csv(file_path, engine='python')
                        load_method = "Python_engine"
                    except:
                        df = pd.read_csv(file_path, engine='python', on_bad_lines='skip')
                        load_method = "Python_skip_bad"
                
                # Get slide name from filename (handle both _features.csv and .csv files)
                slide_name = file_path.stem
                if slide_name.endswith('_features'):
                    slide_name = slide_name[:-9]  # Remove '_features' suffix
                
                # Separate features from metadata
                if 'filename' in df.columns:
                    feature_cols = [col for col in df.columns if col != 'filename']
                    features = df[feature_cols].values
                    filenames = df['filename'].values
                else:
                    features = df.iloc[:, 1:].values
                    filenames = df.iloc[:, 0].values
                
                # Create sample info
                sample_info = pd.DataFrame({
                    'slide_name': slide_name,
                    'tile_filename': filenames,
                    'slide_index': len(all_features),
                    'cell_index': range(len(features))
                })
                
                all_features.append(features)
                all_info.append(sample_info)
                total_cells += len(features)
                successful_files += 1
                
                # Real-time feedback
                load_time = time.time() - start_time
                memory_gb = get_memory_usage()
                print(f"[{i:2d}/{len(feature_files)}] [OK] {len(features):6,} cells | {slide_name[:25]:<25} | {memory_gb:4.1f}GB | {load_time:.1f}s")
                sys.stdout.flush()  # Force immediate display
                
            except Exception as e:
                failed_files += 1
                print(f"[{i:2d}/{len(feature_files)}] [FAIL] | {file_path.name[:25]:<25} | ERROR: {str(e)[:30]}")
                sys.stdout.flush()
                logger.warning(f"Error loading {file_path.name}: {e}")
                continue
        
        print("-" * 70)
        print(f"LOADING SUMMARY: {successful_files} successful, {failed_files} failed")
        print(f"TOTAL CELLS: {total_cells:,}")
        print(f"MEMORY USAGE: {get_memory_usage():.1f} GB")
        sys.stdout.flush()
        
        # Combine all features
        print(f"\nCOMBINING {len(all_features)} feature matrices...")
        print(f"TOTAL CELLS TO COMBINE: {total_cells:,}")
        sys.stdout.flush()
        
        start_time = time.time()
        
        self.combined_features = np.vstack(all_features)
        self.sample_info = pd.concat(all_info, ignore_index=True)
        
        combine_time = time.time() - start_time
        memory_gb = get_memory_usage()
        
        print(f"[OK] Features combined successfully!")
        print(f"FINAL SHAPE: {self.combined_features.shape}")
        print(f"COMBINATION TIME: {combine_time:.1f}s")
        print(f"MEMORY USAGE: {memory_gb:.1f}GB")
        sys.stdout.flush()
        
        # Display results
        print("\nDataset Summary:")
        print_summary("Total slides", self.sample_info['slide_name'].nunique())
        print_summary("Total cells", f"{len(self.sample_info):,}")
        print_summary("Feature dimensions", self.combined_features.shape[1])
        print_summary("Memory usage", f"{get_memory_usage():.1f} GB")
        print_summary("Dataset size", f"{self.combined_features.nbytes / 1e9:.1f} GB")
        
        # Save combined data for checkpoint
        combined_path = self.output_dir / "combined_features.npz"
        print(f"Saving combined data to {combined_path}")
        np.savez_compressed(combined_path, 
                           features=self.combined_features,
                           sample_info=self.sample_info.to_dict('records'))
        
        # Also save as CSV for easy inspection/use
        combined_csv_path = self.output_dir / "combined_features_with_metadata.csv"
        print(f"Saving combined CSV to {combined_csv_path}")
        
        # Create comprehensive CSV with metadata
        combined_df = pd.DataFrame(self.combined_features)
        combined_df.columns = [f"feature_{i}" for i in range(self.combined_features.shape[1])]
        
        # Add basic metadata columns
        for col in ['slide_name', 'tile_filename', 'slide_index', 'cell_index']:
            combined_df.insert(0, col, self.sample_info[col])
        
        # Extract enhanced metadata
        print("Extracting enhanced metadata...")
        
        # Extract diagnostic information from slide names or paths
        diagnostics = []
        centroid_x_coords = []
        centroid_y_coords = []
        tile_counters = []
        
        for i, filename in enumerate(self.sample_info['tile_filename']):
            # Extract diagnostic from slide name or path
            slide_name = self.sample_info.iloc[i]['slide_name']
            diagnostic = extract_diagnostic_from_name(slide_name)
            diagnostics.append(diagnostic)
            
            # Extract coordinates from tile filename
            # Format: cell_{centroidX}_{centroidY}_{counter}.jpg
            coords = extract_coordinates_from_filename(filename)
            centroid_x_coords.append(coords['centroid_x'])
            centroid_y_coords.append(coords['centroid_y'])
            tile_counters.append(coords['counter'])
        
        # Add enhanced metadata columns
        combined_df.insert(1, 'diagnostic', diagnostics)
        combined_df.insert(5, 'centroid_x', centroid_x_coords)
        combined_df.insert(6, 'centroid_y', centroid_y_coords)
        combined_df.insert(7, 'tile_counter', tile_counters)
        
        # Save with efficient compression
        combined_df.to_csv(combined_csv_path, index=False)
        print(f"✅ Combined CSV saved: {len(combined_df):,} rows, {len(combined_df.columns)} columns")
        print(f"   Enhanced metadata: diagnostic, centroid coordinates, tile counter")
        
        print("Feature loading completed!\n")
        return self.combined_features, self.sample_info
    
    def perform_umap(self, n_neighbors=15, min_dist=0.1, n_components=3, max_samples=UMAP_SAMPLE_SIZE):
        """Perform UMAP dimensionality reduction with optimized sampling"""
        print_step(2, 3, "UMAP Dimensionality Reduction")
        
        features = self.combined_features
        sample_info = self.sample_info
        
        # Intelligent sampling for large datasets
        if len(features) > max_samples:
            sampling_ratio = max_samples / len(features) * 100
            print(f"Sampling {max_samples:,} cells for UMAP (from {len(features):,} total - {sampling_ratio:.1f}%)")
            
            # Stratified sampling by slide to maintain representativity
            print("Using stratified sampling by slide to maintain diversity...")
            unique_slides = sample_info['slide_name'].unique()
            cells_per_slide = max_samples // len(unique_slides)
            remaining_cells = max_samples % len(unique_slides)
            
            sampled_indices = []
            for i, slide in enumerate(unique_slides):
                slide_mask = sample_info['slide_name'] == slide
                slide_indices = np.where(slide_mask)[0]
                
                # Add extra cell to first slides if remainder
                slide_sample_size = cells_per_slide + (1 if i < remaining_cells else 0)
                
                if len(slide_indices) > slide_sample_size:
                    slide_sample = np.random.choice(slide_indices, slide_sample_size, replace=False)
                else:
                    slide_sample = slide_indices  # Use all if slide has fewer cells
                
                sampled_indices.extend(slide_sample)
            
            sampled_indices = np.array(sampled_indices)
            features = features[sampled_indices]
            sample_info = sample_info.iloc[sampled_indices].reset_index(drop=True)
            print(f"Stratified sampling completed: {len(features):,} cells from {len(unique_slides)} slides")
        else:
            print(f"Using all {len(features):,} cells for UMAP")
        
        print(f"UMAP parameters: n_neighbors={n_neighbors}, min_dist={min_dist}, n_components={n_components}")
        
        # Use GPU-accelerated UMAP if available
        if GPU_UMAP_AVAILABLE:
            print("🚀 Using GPU-accelerated cuML UMAP")
            reducer = cuUMAP(
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                n_components=n_components,
                random_state=42
            )
        else:
            print("⚠️  Using CPU UMAP (fallback)")
            reducer = UMAP(
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                n_components=n_components,
                random_state=42,
                verbose=False
            )
        
        print(f"RUNNING UMAP transformation (GPU memory optimized)...")
        print(f"PROCESSING {len(features):,} samples with {features.shape[1]} dimensions")
        sys.stdout.flush()
        
        start_time = time.time()
        
        # Use GPU acceleration if available
        if GPU_UMAP_AVAILABLE:
            # Convert to cupy array for GPU processing
            features_gpu = cp.asarray(features.astype('float32'))
            embedding_gpu = reducer.fit_transform(features_gpu)
            # Convert back to CPU for compatibility
            self.umap_embedding = cp.asnumpy(embedding_gpu)
            del features_gpu, embedding_gpu  # Free GPU memory
        else:
            self.umap_embedding = reducer.fit_transform(features)
        
        umap_time = time.time() - start_time
        
        print(f"[OK] UMAP transformation completed in {umap_time:.1f}s ({umap_time/60:.1f}min)")
        sys.stdout.flush()
        
        print(f"\nUMAP completed!")
        print_summary("Time", format_time(umap_time))
        print_summary("Acceleration", "GPU cuML" if GPU_UMAP_AVAILABLE else "CPU")
        print_summary("Output shape", self.umap_embedding.shape)
        print_summary("Memory usage", f"{get_memory_usage():.1f} GB")
        
        # Save UMAP results
        umap_df = pd.DataFrame({
            'umap_x': self.umap_embedding[:, 0],
            'umap_y': self.umap_embedding[:, 1],
            'umap_z': self.umap_embedding[:, 2] if n_components > 2 else 0
        })
        umap_df = pd.concat([sample_info, umap_df], axis=1)
        umap_df.to_csv(self.output_dir / 'umap_coordinates.csv', index=False)
        
        print("UMAP dimensionality reduction completed!\n")
        return self.umap_embedding
    
    def perform_clustering(self):
        """Perform GPU K-means clustering with fixed k=40"""
        print_step(3, 3, f"GPU K-means Clustering (k={self.fixed_k})")
        
        # Use UMAP embedding for clustering
        features_for_clustering = self.umap_embedding
        print("Using UMAP embedding for clustering")
        
        print(f"\nRUNNING GPU K-means clustering with fixed k={self.fixed_k}...")
        print(f"Parameters: k={self.fixed_k}, samples={len(features_for_clustering):,}")
        print(f"Using: cuML GPU acceleration")
        start_time = time.time()
        
        # GPU clustering with cuML (MANDATORY)
        from cuml.cluster import KMeans as cuKMeans
        
        print(f"FITTING GPU model...")
        sys.stdout.flush()
        
        gpu_kmeans = cuKMeans(n_clusters=self.fixed_k, random_state=42, n_init=10)
        self.cluster_labels = gpu_kmeans.fit_predict(features_for_clustering)
        
        clustering_time = time.time() - start_time
        print(f"[OK] GPU Clustering completed in {clustering_time:.1f}s ({clustering_time/60:.1f}min)")
        sys.stdout.flush()
        
        # Calculate metrics
        silhouette_avg = silhouette_score(features_for_clustering, self.cluster_labels)
        unique_clusters, counts = np.unique(self.cluster_labels, return_counts=True)
        
        print(f"\nClustering completed!")
        print_summary("Time", format_time(clustering_time))
        print_summary("Acceleration", "GPU cuML")
        print_summary("Silhouette score", f"{silhouette_avg:.3f}")
        print_summary("Number of clusters", len(unique_clusters))
        print_summary("Largest cluster", f"{max(counts):,} cells")
        print_summary("Smallest cluster", f"{min(counts):,} cells")
        
        # Print cluster statistics
        print("\nCluster statistics:")
        for cluster_id, count in zip(unique_clusters, counts):
            percentage = (count / len(self.cluster_labels)) * 100
            print(f"  Cluster {cluster_id}: {count:,} cells ({percentage:.1f}%)")
        
        # Save results
        clustering_results = {
            'fixed_k': self.fixed_k,
            'silhouette_score': silhouette_avg,
            'cluster_labels': self.cluster_labels.tolist(),
            'cluster_centers': gpu_kmeans.cluster_centers_.tolist(),
            'cluster_sizes': counts.tolist(),
            'acceleration_used': 'GPU_cuML',
            'clustering_time_seconds': clustering_time
        }
        
        with open(self.output_dir / 'clustering_results.json', 'w') as f:
            json.dump(clustering_results, f, indent=2)
        
        print("GPU K-means clustering completed!\n")
        return self.cluster_labels
    
    def generate_visualizations(self):
        """Generate comprehensive visualizations"""
        print("Generating Visualizations...")
        
        if not VISUALIZATION_AVAILABLE:
            print("⚠️  Skipping visualizations - matplotlib/seaborn not available")
            print("   Only saving final results CSV...")
            self._save_final_results()
            return
        
        if self.umap_embedding is None or self.cluster_labels is None:
            print("ERROR: UMAP embedding or cluster labels not available")
            return
        
        visualizations = [
            ("3D UMAP visualization", self._plot_3d_umap),
            ("2D projections", self._plot_2d_projections),
            ("Cluster distribution", self._plot_cluster_distribution),
            ("Final results", self._save_final_results)
        ]
        
        for desc, func in tqdm(visualizations, desc="Generating plots", ncols=80):
            func()
        
        print("All visualizations generated!\n")
    
    def _plot_3d_umap(self):
        """Create 3D UMAP visualization"""
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        
        scatter = ax.scatter(
            self.umap_embedding[:, 0],
            self.umap_embedding[:, 1],
            self.umap_embedding[:, 2],
            c=self.cluster_labels,
            cmap='Spectral',
            s=1,
            alpha=0.6
        )
        
        plt.colorbar(scatter, shrink=0.5, aspect=5)
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        ax.set_zlabel('UMAP 3')
        ax.set_title(f'3D UMAP Visualization (k={self.fixed_k} clusters)')
        
        plt.savefig(self.output_dir / 'umap_3d_clusters.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_2d_projections(self):
        """Create 2D projection plots"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # XY projection
        scatter1 = axes[0].scatter(self.umap_embedding[:, 0], self.umap_embedding[:, 1], 
                                 c=self.cluster_labels, cmap='Spectral', s=1, alpha=0.6)
        axes[0].set_xlabel('UMAP 1')
        axes[0].set_ylabel('UMAP 2')
        axes[0].set_title('UMAP 1 vs UMAP 2')
        
        # XZ projection
        scatter2 = axes[1].scatter(self.umap_embedding[:, 0], self.umap_embedding[:, 2], 
                                 c=self.cluster_labels, cmap='Spectral', s=1, alpha=0.6)
        axes[1].set_xlabel('UMAP 1')
        axes[1].set_ylabel('UMAP 3')
        axes[1].set_title('UMAP 1 vs UMAP 3')
        
        # YZ projection
        scatter3 = axes[2].scatter(self.umap_embedding[:, 1], self.umap_embedding[:, 2], 
                                 c=self.cluster_labels, cmap='Spectral', s=1, alpha=0.6)
        axes[2].set_xlabel('UMAP 2')
        axes[2].set_ylabel('UMAP 3')
        axes[2].set_title('UMAP 2 vs UMAP 3')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'umap_2d_projections.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_cluster_distribution(self):
        """Plot cluster size distribution"""
        unique_clusters, counts = np.unique(self.cluster_labels, return_counts=True)
        
        plt.figure(figsize=(15, 6))
        bars = plt.bar(unique_clusters, counts, alpha=0.7, color='steelblue')
        plt.xlabel('Cluster ID')
        plt.ylabel('Number of Cells')
        plt.title(f'Cluster Size Distribution (k={self.fixed_k})')
        plt.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*max(counts),
                    f'{count}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'cluster_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _save_final_results(self):
        """Save final comprehensive results"""
        # Map back to full dataset if sampling was used
        if len(self.sample_info) < len(self.combined_features):
            print("Mapping cluster assignments back to full dataset...")
            # Create full results with sampling indices
            full_results = pd.DataFrame({
                'cell_index': range(len(self.combined_features)),
                'cluster': -1  # Unassigned
            })
            
            # Map sampled results back
            for i, (_, row) in enumerate(self.sample_info.iterrows()):
                original_idx = row['cell_index']
                full_results.loc[original_idx, 'cluster'] = self.cluster_labels[i]
                full_results.loc[original_idx, 'umap_x'] = self.umap_embedding[i, 0]
                full_results.loc[original_idx, 'umap_y'] = self.umap_embedding[i, 1]
                full_results.loc[original_idx, 'umap_z'] = self.umap_embedding[i, 2]
            
            results_df = full_results
        else:
            # Direct mapping
            results_df = self.sample_info.copy()
            results_df['umap_x'] = self.umap_embedding[:, 0]
            results_df['umap_y'] = self.umap_embedding[:, 1]
            results_df['umap_z'] = self.umap_embedding[:, 2]
            results_df['cluster'] = self.cluster_labels
        
        results_df.to_csv(self.output_dir / 'final_results.csv', index=False)
        
        # Summary statistics
        total_time = time.time() - self.start_time
        summary = {
            'analysis_date': datetime.now().isoformat(),
            'analysis_type': 'gpu_mandatory_clustering',
            'total_processing_time': format_time(total_time),
            'total_slides': self.sample_info['slide_name'].nunique() if 'slide_name' in self.sample_info.columns else 'unknown',
            'total_cells': len(self.combined_features),
            'feature_dimensions': self.combined_features.shape[1],
            'fixed_k': self.fixed_k,
            'gpu_acceleration': 'MANDATORY_VALIDATED',
            'final_memory_usage_gb': get_memory_usage(),
            'umap_parameters': {
                'n_components': 3,
                'n_neighbors': 15,
                'min_dist': 0.1,
                'max_samples': UMAP_SAMPLE_SIZE
            }
        }
        
        with open(self.output_dir / 'analysis_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Phase 1 Clustering Analysis - GPU MANDATORY (k=40 Fixed)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python 05_clustering_analysis_phase1.py                    # Full pipeline
  python 05_clustering_analysis_phase1.py --combine-only     # Only combine features
  python 05_clustering_analysis_phase1.py --features-dir /path/to/features/
  python 05_clustering_analysis_phase1.py --process-all-subdirs --combine-only  # Combine all subdirs into single CSV
        """
    )
    
    parser.add_argument(
        "--features-dir", 
        type=str,
        default="/u/trinhvq/Documents/maxencepelloux/HE/THESIS_PANK_DEV/output/features",
        help="Directory containing feature CSV files or subdirectories with features (default: %(default)s)"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str, 
        default="output/clustering_results_phase1",
        help="Output directory for results (default: %(default)s)"
    )
    
    parser.add_argument(
        "--combine-only",
        action="store_true",
        help="Only combine feature files into single CSV, skip clustering analysis"
    )
    
    parser.add_argument(
        "--process-all-subdirs",
        action="store_true",
        help="Process all subdirectories in features directory and combine into single CSV (e.g., Cancer100, Cancer200, etc.)"
    )
    
    parser.add_argument(
        "--fixed-k",
        type=int,
        default=FIXED_K,
        help=f"Fixed number of clusters for K-means (default: {FIXED_K})"
    )
    
    return parser.parse_args()

def process_all_subdirectories(args):
    """Process all subdirectories in the features directory and combine into single CSV"""
    
    # Use the features directory directly
    base_features_dir = Path(args.features_dir)
    
    print("="*70)
    print("PANK THESIS - PROCESS ALL SUBDIRECTORIES MODE")
    print("="*70)
    print(f"Base features directory: {base_features_dir}")
    print(f"Mode: {'COMBINE ONLY' if args.combine_only else 'FULL PIPELINE'}")
    print("Output: SINGLE COMBINED CSV FROM ALL SUBDIRECTORIES")
    print("="*70)
    
    # Find all subdirectories containing feature files
    subdirs = []
    for item in base_features_dir.iterdir():
        if item.is_dir():
            # Check if this directory contains feature files
            # Look for .csv files (not necessarily *_features.csv in subdirectories)
            feature_files = list(item.glob("*.csv"))
            if feature_files:
                subdirs.append(item)
    
    if not subdirs:
        print(f"❌ No feature subdirectories found in {base_features_dir}")
        return
    
    print(f"Found {len(subdirs)} feature subdirectories:")
    total_feature_files = 0
    for subdir in subdirs:
        feature_count = len(list(subdir.glob("*.csv")))
        total_feature_files += feature_count
        print(f"  • {subdir.name} ({feature_count} CSV files)")
    
    print(f"\nTotal CSV files across all subdirectories: {total_feature_files}")
    print("\n" + "="*70)
    
    # Create combined analysis class
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("🔄 COMBINING ALL FEATURES FROM ALL SUBDIRECTORIES...")
    print("This will create ONE large CSV with all features combined")
    print("-" * 50)
    
    # Combined data storage
    all_combined_features = []
    all_combined_info = []
    total_cells_all = 0
    
    start_time = time.time()
    
    # Process each subdirectory and accumulate data
    for i, subdir in enumerate(subdirs, 1):
        print(f"\n📂 Loading subdirectory {i}/{len(subdirs)}: {subdir.name}")
        
        try:
            # Get feature files for this subdirectory
            feature_files = list(subdir.glob("*.csv"))
            
            if not feature_files:
                print(f"   ⚠️  No CSV files in {subdir.name}")
                continue
            
            print(f"   Found {len(feature_files)} CSV files")
            
            # Process each feature file in this subdirectory
            subdir_features = []
            subdir_info = []
            subdir_cells = 0
            
            for j, file_path in enumerate(feature_files, 1):
                try:
                    # Read CSV file
                    df = pd.read_csv(file_path)
                    # Get slide name from filename (without .csv extension)
                    slide_name = file_path.stem
                    
                    # Separate features from metadata
                    if 'filename' in df.columns:
                        feature_cols = [col for col in df.columns if col != 'filename']
                        features = df[feature_cols].values
                        filenames = df['filename'].values
                    else:
                        features = df.iloc[:, 1:].values
                        filenames = df.iloc[:, 0].values
                    
                    # Create sample info with subdirectory information
                    sample_info = pd.DataFrame({
                        'slide_name': slide_name,
                        'tile_filename': filenames,
                        'subdirectory': subdir.name,  # Add subdirectory info
                        'slide_index': len(all_combined_features) + len(subdir_features),
                        'cell_index': range(len(features))
                    })
                    
                    subdir_features.append(features)
                    subdir_info.append(sample_info)
                    subdir_cells += len(features)
                    
                    if j % 10 == 0 or j == len(feature_files):
                        print(f"   Progress: {j}/{len(feature_files)} files processed")
                    
                except Exception as e:
                    print(f"   ❌ Error loading {file_path.name}: {str(e)}")
                    continue
            
            # Combine this subdirectory's data
            if subdir_features:
                combined_subdir_features = np.vstack(subdir_features)
                combined_subdir_info = pd.concat(subdir_info, ignore_index=True)
                
                all_combined_features.append(combined_subdir_features)
                all_combined_info.append(combined_subdir_info)
                total_cells_all += subdir_cells
                
                print(f"   ✅ {subdir.name}: {subdir_cells:,} cells loaded")
            else:
                print(f"   ⚠️  No valid features loaded from {subdir.name}")
                
        except Exception as e:
            print(f"   ❌ Error processing {subdir.name}: {str(e)}")
            continue
    
    # Final combination of all data
    if not all_combined_features:
        print("❌ No features were successfully loaded from any subdirectory")
        return False
    
    print(f"\n🔄 FINAL COMBINATION OF ALL DATA...")
    print(f"Total cells from all subdirectories: {total_cells_all:,}")
    
    # Combine all features and info
    final_combined_features = np.vstack(all_combined_features)
    final_combined_info = pd.concat(all_combined_info, ignore_index=True)
    
    # Reset cell indices globally
    final_combined_info['cell_index'] = range(len(final_combined_info))
    
    print(f"Final combined shape: {final_combined_features.shape}")
    print(f"Memory usage: {get_memory_usage():.1f} GB")
    
    # Create comprehensive CSV with enhanced metadata
    print("\n🔄 CREATING COMPREHENSIVE CSV WITH ENHANCED METADATA...")
    
    # Create DataFrame with features
    combined_df = pd.DataFrame(final_combined_features)
    combined_df.columns = [f"feature_{i}" for i in range(final_combined_features.shape[1])]
    
    # Add basic metadata columns
    for col in ['slide_name', 'tile_filename', 'subdirectory', 'slide_index', 'cell_index']:
        combined_df.insert(0, col, final_combined_info[col])
    
    # Extract enhanced metadata
    print("Extracting enhanced metadata...")
    
    diagnostics = []
    centroid_x_coords = []
    centroid_y_coords = []
    tile_counters = []
    
    for i, filename in enumerate(final_combined_info['tile_filename']):
        # Extract diagnostic from subdirectory name (more reliable than slide name)
        subdirectory = final_combined_info.iloc[i]['subdirectory']
        diagnostic = extract_diagnostic_from_name(subdirectory)
        diagnostics.append(diagnostic)
        
        # Extract coordinates from tile filename
        coords = extract_coordinates_from_filename(filename)
        centroid_x_coords.append(coords['centroid_x'])
        centroid_y_coords.append(coords['centroid_y'])
        tile_counters.append(coords['counter'])
    
    # Add enhanced metadata columns
    combined_df.insert(1, 'diagnostic', diagnostics)
    combined_df.insert(6, 'centroid_x', centroid_x_coords)
    combined_df.insert(7, 'centroid_y', centroid_y_coords)
    combined_df.insert(8, 'tile_counter', tile_counters)
    
    # Save combined files
    print("\n💾 SAVING COMBINED FILES...")
    
    # Save compressed numpy format
    combined_npz_path = output_dir / "ALL_COMBINED_features.npz"
    np.savez_compressed(combined_npz_path, 
                       features=final_combined_features,
                       sample_info=final_combined_info.to_dict('records'))
    
    # Save comprehensive CSV
    combined_csv_path = output_dir / "ALL_COMBINED_features_with_metadata.csv"
    combined_df.to_csv(combined_csv_path, index=False)
    
    total_time = time.time() - start_time
    
    # Final summary
    print("\n" + "="*70)
    print("ALL SUBDIRECTORIES COMBINED SUCCESSFULLY!")
    print("="*70)
    
    print("Dataset Summary:")
    print(f"  • Total subdirectories processed: {len(subdirs)}")
    print(f"  • Total slides: {final_combined_info['slide_name'].nunique()}")
    print(f"  • Total cells: {len(final_combined_info):,}")
    print(f"  • Feature dimensions: {final_combined_features.shape[1]}")
    print(f"  • Processing time: {format_time(total_time)}")
    print(f"  • Memory usage: {get_memory_usage():.1f} GB")
    
    # Diagnostic breakdown
    diagnostic_counts = pd.Series(diagnostics).value_counts()
    print(f"\nDiagnostic breakdown:")
    for diagnostic, count in diagnostic_counts.items():
        print(f"  • {diagnostic}: {count:,} cells")
    
    print(f"\nGenerated Files:")
    print(f"  • {combined_npz_path} - Compressed numpy format")
    print(f"  • {combined_csv_path} - CSV with enhanced metadata")
    print(f"    Columns: slide_name, diagnostic, tile_filename, subdirectory, slide_index,")
    print(f"             cell_index, centroid_x, centroid_y, tile_counter, feature_0...feature_N")
    
    if args.combine_only:
        print(f"\n📋 Next steps:")
        print(f"  1. Inspect the combined CSV file ({combined_csv_path})")
        print(f"  2. Run clustering on combined data")
        return True
    else:
        # Continue with clustering on combined data
        print(f"\n🔄 CONTINUING WITH CLUSTERING ON COMBINED DATA...")
        print(f"This will cluster ALL {total_cells_all:,} cells together")
        
        # Create temporary analysis object for clustering
        temp_analysis = GPUClusteringAnalysis("dummy", str(output_dir), args.fixed_k)
        temp_analysis.combined_features = final_combined_features
        temp_analysis.sample_info = final_combined_info
        temp_analysis.start_time = start_time
        
        # Run clustering pipeline
        validate_gpu_setup(skip_for_combine_only=False)
        umap_embedding = temp_analysis.perform_umap()
        cluster_labels = temp_analysis.perform_clustering()
        temp_analysis.generate_visualizations()
        
        total_time = time.time() - start_time
        print(f"\n✅ FULL PIPELINE COMPLETED ON COMBINED DATA!")
        print(f"Total processing time: {format_time(total_time)}")
        
        return True

def main():
    """Main execution function with argument parsing"""
    # Parse arguments
    args = parse_arguments()
    
    # Handle --process-all-subdirs mode
    if args.process_all_subdirs:
        return process_all_subdirectories(args)
    
    print("="*70)
    print("PANK THESIS - CLUSTERING ANALYSIS PHASE 1")
    print("="*70)
    print(f"Mode: {'COMBINE ONLY' if args.combine_only else 'FULL PIPELINE'}")
    print(f"Features directory: {args.features_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Fixed k clusters: {args.fixed_k}")
    print("="*70)
    
    try:
        # Initialize analysis (GPU validation depends on mode)
        if args.combine_only:
            print("🔄 COMBINE-ONLY MODE: Skipping GPU validation")
            print("   Features will be combined into CSV without clustering")
        else:
            # Full GPU validation for clustering pipeline
            validate_gpu_setup(skip_for_combine_only=False)
        
        analysis = GPUClusteringAnalysis(args.features_dir, args.output_dir, args.fixed_k)
        
        # Step 1: Always combine features
        print_header("STEP 1: COMBINING FEATURE FILES")
        features, sample_info = analysis.load_and_combine_features()
        
        if args.combine_only:
            # COMBINE-ONLY MODE: Stop here
            total_time = time.time() - analysis.start_time
            print_header("COMBINE-ONLY MODE COMPLETED")
            
            print("✅ Feature combination completed successfully!")
            print()
            print("Results:")
            print_summary("Total slides", sample_info['slide_name'].nunique())
            print_summary("Total cells", f"{len(features):,}")
            print_summary("Feature dimensions", features.shape[1])
            print_summary("Processing time", format_time(total_time))
            print_summary("Memory usage", f"{get_memory_usage():.1f} GB")
            print_summary("Output directory", args.output_dir)
            
            print("\nGenerated Files:")
            print("  • combined_features.npz - Compressed numpy format")
            print("  • combined_features_with_metadata.csv - CSV with enhanced metadata")
            print("    Columns: slide_name, diagnostic, tile_filename, slide_index, cell_index,")
            print("             centroid_x, centroid_y, tile_counter, feature_0...feature_N")
            print()
            print("📋 Next steps:")
            print("  1. Inspect the combined CSV file")
            print("  2. Run full pipeline: python 05_clustering_analysis_phase1.py")
            print("  3. Or run with custom parameters: --features-dir /path/to/features/")
            
            return
        
        # FULL PIPELINE MODE: Continue with clustering
        print_header("FULL PIPELINE MODE: CONTINUING WITH CLUSTERING")
        
        # Step 2: UMAP
        print_header("STEP 2: UMAP DIMENSIONALITY REDUCTION")
        umap_embedding = analysis.perform_umap()
        
        # Step 3: Clustering  
        print_header("STEP 3: GPU K-MEANS CLUSTERING")
        cluster_labels = analysis.perform_clustering()
        
        # Step 4: Visualizations
        print_header("STEP 4: GENERATING VISUALIZATIONS")
        analysis.generate_visualizations()
        
        # Final summary
        total_time = time.time() - analysis.start_time
        print_header("GPU CLUSTERING ANALYSIS COMPLETED")
        
        print("Final Results:")
        print_summary("Total processing time", format_time(total_time))
        print_summary("Acceleration method", "GPU cuML (VALIDATED)")
        print_summary("Fixed clusters (k)", args.fixed_k)
        print_summary("Total cells analyzed", f"{len(features):,}")
        print_summary("Results directory", args.output_dir)
        print_summary("Final memory usage", f"{get_memory_usage():.1f} GB")
        
        print("\nGenerated Files:")
        print("  • combined_features_with_metadata.csv - Combined features with metadata")
        print("  • umap_3d_clusters.png - 3D cluster visualization")
        print("  • cluster_distribution.png - Cluster size analysis")
        print("  • final_results.csv - Complete cell assignments")
        print("  • analysis_summary.json - Execution summary")
        
    except Exception as e:
        print(f"ERROR: Analysis failed: {e}")
        raise

if __name__ == "__main__":
    # Test GPU setup immediately on import (unless combine-only mode)
    if "--combine-only" not in sys.argv:
        GPU_CUML_AVAILABLE = validate_gpu_setup(skip_for_combine_only=False)
    else:
        GPU_CUML_AVAILABLE = True  # Skip validation for combine-only
        print("🔄 Skipping GPU validation for --combine-only mode")
    
    main() 