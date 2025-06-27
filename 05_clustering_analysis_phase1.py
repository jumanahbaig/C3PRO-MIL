#!/usr/bin/env python3
"""
Phase 1: Clustering Analysis on Current Data (100 slides)
Following Vincent's directives for thesis project

This script:
1. Combines all feature CSV files into a single matrix
2. Applies Elbow Method to determine optimal number of clusters
3. Performs UMAP dimensionality reduction
4. Applies K-means clustering with optimal k
5. Generates comprehensive visualizations

Copyright (c) 2024 Maxence PELLOUX
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score
import umap
from pathlib import Path
import sys
import logging
import time
from tqdm import tqdm
import warnings
import pickle
import json
from datetime import datetime
import psutil
import os

# GPU acceleration imports
try:
    from cuml.cluster import KMeans as cuKMeans
    from cuml.metrics import silhouette_score as cu_silhouette_score
    GPU_CUML_AVAILABLE = True
    print("GPU acceleration (cuML) available")
except ImportError:
    GPU_CUML_AVAILABLE = False
    print("GPU acceleration (cuML) not available - using CPU")

warnings.filterwarnings("ignore")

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

class ClusteringAnalysis:
    """Comprehensive clustering analysis for cellular features"""
    
    def __init__(self, features_dir, output_dir="clustering_results_phase1"):
        print_header("CELLULAR CLUSTERING ANALYSIS - PHASE 1")
        
        self.features_dir = Path(features_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Results storage
        self.combined_features = None
        self.sample_info = None
        self.umap_embedding = None
        self.optimal_k = None
        self.cluster_labels = None
        self.elbow_results = None
        
        # Timing
        self.start_time = time.time()
        
        print_summary("Features directory", self.features_dir)
        print_summary("Output directory", self.output_dir)
        print_summary("Initial memory usage", f"{get_memory_usage():.1f} GB")
    
    def load_and_combine_features(self):
        """Load all feature CSV files and combine into single matrix"""
        print_step(1, 5, "Loading and Combining Feature Files")
        
        feature_files = list(self.features_dir.glob("*_features.csv"))
        
        if not feature_files:
            raise ValueError(f"No feature files found in {self.features_dir}")
        
        print(f"Found {len(feature_files)} feature files")
        
        all_features = []
        all_info = []
        total_cells = 0
        
        # Progress bar for file loading with detailed feedback
        successful_files = 0
        failed_files = 0
        
        print(f"\n🔄 Loading {len(feature_files)} feature files...")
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
                
                slide_name = file_path.stem.replace('_features', '')
                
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
                print(f"[{i:2d}/{len(feature_files)}] ✅ {len(features):6,} cells | {slide_name[:25]:<25} | {memory_gb:4.1f}GB | {load_time:.1f}s")
                sys.stdout.flush()  # Force immediate display
                
            except Exception as e:
                failed_files += 1
                print(f"[{i:2d}/{len(feature_files)}] ❌ FAILED | {file_path.name[:25]:<25} | ERROR: {str(e)[:30]}")
                sys.stdout.flush()
                logger.warning(f"Error loading {file_path.name}: {e}")
                continue
        
        print("-" * 70)
        print(f"📊 Loading Summary: {successful_files} ✅ successful, {failed_files} ❌ failed")
        print(f"💾 Total cells loaded: {total_cells:,}")
        print(f"🧠 Current memory usage: {get_memory_usage():.1f} GB")
        sys.stdout.flush()
        
        # Combine all features
        print(f"\n🔄 Combining {len(all_features)} feature matrices...")
        print(f"💾 Total cells to combine: {total_cells:,}")
        sys.stdout.flush()
        
        start_time = time.time()
        
        self.combined_features = np.vstack(all_features)
        self.sample_info = pd.concat(all_info, ignore_index=True)
        
        combine_time = time.time() - start_time
        memory_gb = get_memory_usage()
        
        print(f"✅ Features combined successfully!")
        print(f"📊 Final shape: {self.combined_features.shape}")
        print(f"⏱️  Combination time: {combine_time:.1f}s")
        print(f"🧠 Memory usage: {memory_gb:.1f}GB")
        sys.stdout.flush()
        
        # Display results
        print("\nDataset Summary:")
        print_summary("Total slides", self.sample_info['slide_name'].nunique())
        print_summary("Total cells", f"{len(self.sample_info):,}")
        print_summary("Feature dimensions", self.combined_features.shape[1])
        print_summary("Memory usage", f"{get_memory_usage():.1f} GB")
        print_summary("Dataset size", f"{self.combined_features.nbytes / 1e9:.1f} GB")
        
        # Save combined data
        combined_path = self.output_dir / "combined_features.npz"
        print(f"Saving combined data to {combined_path}")
        np.savez_compressed(combined_path, 
                           features=self.combined_features,
                           sample_info=self.sample_info.to_dict('records'))
        
        print("Feature loading completed!\n")
        return self.combined_features, self.sample_info
    
    def elbow_method_analysis(self, k_range=None, n_samples=500000, acceleration='standard'):
        """Determine optimal number of clusters using elbow method"""
        print_step(2, 5, "Elbow Method Analysis - Finding Optimal K")
        
        if k_range is None:
            k_range = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
        
        # Smart sampling strategy
        features = self.combined_features
        total_cells = len(features)
        
        if n_samples is None:
            print(f"Using FULL DATASET for elbow analysis: {total_cells:,} cells")
            print("This will take significantly longer but provide maximum accuracy...")
            features_for_elbow = features
        elif total_cells > n_samples:
            sampling_ratio = n_samples / total_cells * 100
            print(f"Sampling {n_samples:,} cells for elbow analysis (from {total_cells:,} total - {sampling_ratio:.1f}%)")
            
            # Stratified sampling by slide to maintain representativity
            print("Using stratified sampling by slide to maintain diversity...")
            unique_slides = self.sample_info['slide_name'].unique()
            cells_per_slide = n_samples // len(unique_slides)
            remaining_cells = n_samples % len(unique_slides)
            
            sampled_indices = []
            for i, slide in enumerate(unique_slides):
                slide_mask = self.sample_info['slide_name'] == slide
                slide_indices = np.where(slide_mask)[0]
                
                # Add extra cell to first slides if remainder
                slide_sample_size = cells_per_slide + (1 if i < remaining_cells else 0)
                
                if len(slide_indices) > slide_sample_size:
                    slide_sample = np.random.choice(slide_indices, slide_sample_size, replace=False)
                else:
                    slide_sample = slide_indices  # Use all if slide has fewer cells
                
                sampled_indices.extend(slide_sample)
            
            sampled_indices = np.array(sampled_indices)
            features_for_elbow = features[sampled_indices]
            print(f"Stratified sampling completed: {len(features_for_elbow):,} cells from {len(unique_slides)} slides")
            
        else:
            print(f"Using all {total_cells:,} cells for analysis (dataset size manageable)")
            features_for_elbow = features
        
        print(f"Testing k values: {k_range}")
        print(f"Dataset for elbow method: {len(features_for_elbow):,} cells, {features_for_elbow.shape[1]} dimensions")
        print(f"Acceleration mode: {acceleration}")
        
        inertias = []
        silhouette_scores = []
        start_time = time.time()
        
        print(f"\n🔄 Testing {len(k_range)} different k values...")
        print("Progress: [k] [Acceleration] [Inertia] [Silhouette] [Time] [Memory]")
        print("-" * 75)
        
        for i, k in enumerate(k_range, 1):
            iter_start = time.time()
            
            # Choose clustering algorithm based on acceleration mode
            if acceleration == 'gpu' and GPU_CUML_AVAILABLE:
                kmeans = cuKMeans(n_clusters=k, random_state=42, n_init=10)
                accel_type = "GPU_cuML"
            elif acceleration == 'minibatch':
                kmeans = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=10, batch_size=10000)
                accel_type = "CPU_MiniBatch"
            else:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                accel_type = "CPU_Standard"
            
            labels = kmeans.fit_predict(features_for_elbow)
            inertias.append(kmeans.inertia_)
            
            # Calculate silhouette score
            if len(features_for_elbow) > 10000:
                sample_idx = np.random.choice(len(features_for_elbow), 10000, replace=False)
                sil_score = silhouette_score(features_for_elbow[sample_idx], labels[sample_idx])
            else:
                sil_score = silhouette_score(features_for_elbow, labels)
            silhouette_scores.append(sil_score)
            
            iter_time = time.time() - iter_start
            memory_gb = get_memory_usage()
            
            print(f"[{i:2d}/{len(k_range)}] k={k:2d} | {accel_type:<12} | {kmeans.inertia_:.2e} | {sil_score:.3f} | {iter_time:5.1f}s | {memory_gb:4.1f}GB")
            sys.stdout.flush()
        
        print("-" * 75)
        
        self.elbow_results = {
            'k_values': k_range,
            'inertias': inertias,
            'silhouette_scores': silhouette_scores
        }
        
        # Find optimal k
        self.optimal_k = self._find_elbow_point(k_range, inertias)
        
        print(f"\nOptimal k determined: {self.optimal_k}")
        print(f"Elbow analysis completed in {format_time(time.time() - start_time)}")
        
        # Generate plots
        self._plot_elbow_analysis()
        print("Elbow method analysis completed!\n")
        
        return self.optimal_k
    
    def _find_elbow_point(self, k_values, inertias):
        """Find the elbow point in the inertia curve"""
        # Calculate rate of change
        diffs = np.diff(inertias)
        second_diffs = np.diff(diffs)
        
        # Find the point where the second derivative is maximum
        elbow_idx = np.argmax(second_diffs) + 1
        
        # Validate elbow point makes sense
        if elbow_idx >= len(k_values) - 1:
            elbow_idx = len(k_values) // 2  # Fallback to middle value
        
        return k_values[elbow_idx]
    
    def _plot_elbow_analysis(self):
        """Plot elbow method results"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Elbow curve
        ax1.plot(self.elbow_results['k_values'], self.elbow_results['inertias'], 'bo-')
        ax1.axvline(x=self.optimal_k, color='red', linestyle='--', 
                   label=f'Optimal k={self.optimal_k}')
        ax1.set_xlabel('Number of Clusters (k)')
        ax1.set_ylabel('Inertia')
        ax1.set_title('Elbow Method For Optimal k')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Silhouette scores
        ax2.plot(self.elbow_results['k_values'], self.elbow_results['silhouette_scores'], 'go-')
        ax2.axvline(x=self.optimal_k, color='red', linestyle='--', 
                   label=f'Optimal k={self.optimal_k}')
        ax2.set_xlabel('Number of Clusters (k)')
        ax2.set_ylabel('Silhouette Score')
        ax2.set_title('Silhouette Analysis')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'elbow_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save results
        with open(self.output_dir / 'elbow_results.json', 'w') as f:
            json.dump(self.elbow_results, f, indent=2)
    
    def perform_umap(self, n_neighbors=15, min_dist=0.1, n_components=3, n_samples=100000):
        """Perform UMAP dimensionality reduction"""
        print_step(3, 5, "UMAP Dimensionality Reduction")
        
        features = self.combined_features
        sample_info = self.sample_info
        
        # Sample if too large
        if len(features) > n_samples:
            print(f"Sampling {n_samples:,} cells for UMAP (from {len(features):,} total)")
            indices = np.random.choice(len(features), n_samples, replace=False)
            features = features[indices]
            sample_info = sample_info.iloc[indices].reset_index(drop=True)
        else:
            print(f"Using all {len(features):,} cells for UMAP")
        
        print(f"UMAP parameters: n_neighbors={n_neighbors}, min_dist={min_dist}, n_components={n_components}")
        
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_components=n_components,
            random_state=42,
            verbose=False
        )
        
        print(f"🔄 Running UMAP transformation... (this may take several minutes)")
        print(f"💾 Processing {len(features):,} samples with {features.shape[1]} dimensions")
        sys.stdout.flush()
        
        start_time = time.time()
        self.umap_embedding = reducer.fit_transform(features)
        umap_time = time.time() - start_time
        
        print(f"✅ UMAP transformation completed in {umap_time:.1f}s ({umap_time/60:.1f}min)")
        sys.stdout.flush()
        
        print(f"\nUMAP completed!")
        print_summary("Time", format_time(umap_time))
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
    
    def perform_clustering(self, k=None, acceleration='standard'):
        """Perform K-means clustering with optimal k"""
        if k is None:
            k = self.optimal_k
            
        print_step(4, 5, f"K-means Clustering (k={k})")
        
        # Use UMAP embedding for clustering if available
        if self.umap_embedding is not None:
            features_for_clustering = self.umap_embedding
            print("Using UMAP embedding for clustering")
        else:
            features_for_clustering = self.combined_features
            print("Using raw features for clustering")
        
        print(f"\n🔄 Running final K-means clustering...")
        print(f"Parameters: k={k}, samples={len(features_for_clustering):,}, acceleration={acceleration}")
        start_time = time.time()
        
        # Choose clustering algorithm based on acceleration mode
        if acceleration == 'gpu' and GPU_CUML_AVAILABLE:
            kmeans = cuKMeans(n_clusters=k, random_state=42, n_init=10)
            accel_type = "GPU cuML"
        elif acceleration == 'minibatch':
            kmeans = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=10, batch_size=10000)
            accel_type = "CPU MiniBatch"
        else:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            accel_type = "CPU Standard"
        
        print(f"💻 Using: {accel_type}")
        print(f"🔄 Fitting model... (this may take several minutes)")
        sys.stdout.flush()
        
        self.cluster_labels = kmeans.fit_predict(features_for_clustering)
        
        clustering_time = time.time() - start_time
        print(f"✅ Final clustering completed in {clustering_time:.1f}s ({clustering_time/60:.1f}min)")
        sys.stdout.flush()
        
        # Calculate metrics
        silhouette_avg = silhouette_score(features_for_clustering, self.cluster_labels)
        unique_clusters, counts = np.unique(self.cluster_labels, return_counts=True)
        
        print(f"\nClustering completed!")
        print_summary("Time", format_time(clustering_time))
        print_summary("Silhouette score", f"{silhouette_avg:.3f}")
        print_summary("Number of clusters", len(unique_clusters))
        print_summary("Largest cluster", f"{max(counts):,} cells")
        print_summary("Smallest cluster", f"{min(counts):,} cells")
        
        # Save results
        clustering_results = {
            'optimal_k': k,
            'silhouette_score': silhouette_avg,
            'cluster_labels': self.cluster_labels.tolist(),
            'cluster_centers': kmeans.cluster_centers_.tolist(),
            'cluster_sizes': counts.tolist()
        }
        
        with open(self.output_dir / 'clustering_results.json', 'w') as f:
            json.dump(clustering_results, f, indent=2)
        
        print("K-means clustering completed!\n")
        return self.cluster_labels
    
    def generate_visualizations(self):
        """Generate comprehensive visualizations"""
        print_step(5, 5, "Generating Visualizations")
        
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
        ax.set_title(f'3D UMAP Visualization (k={self.optimal_k} clusters)')
        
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
        
        plt.figure(figsize=(12, 6))
        bars = plt.bar(unique_clusters, counts, alpha=0.7, color='steelblue')
        plt.xlabel('Cluster ID')
        plt.ylabel('Number of Cells')
        plt.title(f'Cluster Size Distribution (k={self.optimal_k})')
        plt.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*max(counts),
                    f'{count}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'cluster_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Print cluster statistics
        print("\nCluster statistics:")
        for cluster_id, count in zip(unique_clusters, counts):
            percentage = (count / len(self.cluster_labels)) * 100
            print(f"  Cluster {cluster_id}: {count:,} cells ({percentage:.1f}%)")
    
    def _save_final_results(self):
        """Save final comprehensive results"""
        # Combine all results into single DataFrame
        results_df = self.sample_info.copy()
        
        if self.umap_embedding is not None:
            results_df['umap_x'] = self.umap_embedding[:, 0]
            results_df['umap_y'] = self.umap_embedding[:, 1]
            results_df['umap_z'] = self.umap_embedding[:, 2]
        
        if self.cluster_labels is not None:
            results_df['cluster'] = self.cluster_labels
        
        results_df.to_csv(self.output_dir / 'final_results.csv', index=False)
        
        # Summary statistics
        summary = {
            'analysis_date': datetime.now().isoformat(),
            'total_cells': len(self.sample_info),
            'total_slides': self.sample_info['slide_name'].nunique(),
            'feature_dimensions': self.combined_features.shape[1],
            'optimal_k': self.optimal_k,
            'umap_parameters': {
                'n_components': 3,
                'n_neighbors': 15,
                'min_dist': 0.1
            }
        }
        
        with open(self.output_dir / 'analysis_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        # Summary
        total_time = time.time() - self.start_time
        summary = {
            'analysis_date': datetime.now().isoformat(),
            'total_processing_time': format_time(total_time),
            'total_cells': len(self.sample_info),
            'total_slides': self.sample_info['slide_name'].nunique(),
            'feature_dimensions': self.combined_features.shape[1],
            'optimal_k': self.optimal_k,
            'final_memory_usage_gb': get_memory_usage(),
            'umap_parameters': {
                'n_components': 3,
                'n_neighbors': 15,
                'min_dist': 0.1
            }
        }
        
        with open(self.output_dir / 'analysis_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

def main():
    """Main execution function"""
    # Configuration
    features_dir = "/u/trinhvq/Documents/maxencepelloux/HE/THESIS_PANK_DEV/output/features/QuPath_MP_PDAC100"
    output_dir = "output/clustering_results_phase1"
    
    # Sampling strategy configuration
    # For 22M cells dataset:
    # - 500K cells = 2.3% sampling (good balance speed/accuracy)
    # - 1M cells = 4.5% sampling (higher accuracy, slower)
    # - None = full dataset (maximum accuracy, much slower)
    elbow_sample_size = None  # Full dataset for maximum robustness
    
    # Acceleration strategy
    # - 'gpu': cuML GPU acceleration (fastest, requires RAPIDS)
    # - 'minibatch': MiniBatchKMeans CPU (fast approximation)
    # - 'standard': Standard KMeans CPU (slowest but exact)
    acceleration_mode = 'gpu' if GPU_CUML_AVAILABLE else 'minibatch'
    
    try:
        # Initialize analysis
        analysis = ClusteringAnalysis(features_dir, output_dir)
        
        # Run complete pipeline
        features, sample_info = analysis.load_and_combine_features()
        optimal_k = analysis.elbow_method_analysis(n_samples=elbow_sample_size, acceleration=acceleration_mode)
        umap_embedding = analysis.perform_umap()
        cluster_labels = analysis.perform_clustering(optimal_k, acceleration=acceleration_mode)
        analysis.generate_visualizations()
        
        # Final summary
        total_time = time.time() - analysis.start_time
        print_header("ANALYSIS COMPLETED SUCCESSFULLY")
        
        print("Final Results:")
        print_summary("Total processing time", format_time(total_time))
        print_summary("Optimal clusters (k)", optimal_k)
        print_summary("Total cells analyzed", f"{len(features):,}")
        print_summary("Results directory", output_dir)
        print_summary("Final memory usage", f"{get_memory_usage():.1f} GB")
        
        print("\nNext steps:")
        print("  1. Review elbow_analysis.png for k selection validation")
        print("  2. Examine umap_3d_clusters.png for cluster visualization") 
        print("  3. Check final_results.csv for detailed cell assignments")
        
    except Exception as e:
        print(f"ERROR: Analysis failed: {e}")
        raise

if __name__ == "__main__":
    main() 