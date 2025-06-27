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
from sklearn.cluster import KMeans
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

warnings.filterwarnings("ignore")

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
        
        logger.info(f"Initialized clustering analysis")
        logger.info(f"Features directory: {self.features_dir}")
        logger.info(f"Output directory: {self.output_dir}")
    
    def load_and_combine_features(self):
        """Load all feature CSV files and combine into single matrix"""
        logger.info("Loading and combining feature files...")
        
        feature_files = list(self.features_dir.glob("*_features.csv"))
        logger.info(f"Found {len(feature_files)} feature files")
        
        if not feature_files:
            raise ValueError(f"No feature files found in {self.features_dir}")
        
        all_features = []
        all_info = []
        
        for file_path in tqdm(feature_files, desc="Loading features"):
            try:
                df = pd.read_csv(file_path)
                
                # Extract slide info from filename
                slide_name = file_path.stem.replace('_features', '')
                
                # Separate features from metadata
                if 'filename' in df.columns:
                    feature_cols = [col for col in df.columns if col != 'filename']
                    features = df[feature_cols].values
                    filenames = df['filename'].values
                else:
                    # Assume all columns except first are features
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
                
            except Exception as e:
                logger.warning(f"Error loading {file_path}: {e}")
                continue
        
        # Combine all features
        self.combined_features = np.vstack(all_features)
        self.sample_info = pd.concat(all_info, ignore_index=True)
        
        logger.info(f"Combined features shape: {self.combined_features.shape}")
        logger.info(f"Total cells: {len(self.sample_info)}")
        logger.info(f"Feature dimensions: {self.combined_features.shape[1]}")
        
        # Save combined data
        combined_path = self.output_dir / "combined_features.npz"
        np.savez_compressed(combined_path, 
                           features=self.combined_features,
                           sample_info=self.sample_info.to_dict('records'))
        logger.info(f"Saved combined features to {combined_path}")
        
        return self.combined_features, self.sample_info
    
    def elbow_method_analysis(self, k_range=None, n_samples=50000):
        """Determine optimal number of clusters using elbow method"""
        logger.info("Performing Elbow Method analysis...")
        
        if k_range is None:
            k_range = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
        
        # Sample data if too large for computational efficiency
        features = self.combined_features
        if len(features) > n_samples:
            logger.info(f"Sampling {n_samples} cells for elbow analysis")
            indices = np.random.choice(len(features), n_samples, replace=False)
            features = features[indices]
        
        inertias = []
        silhouette_scores = []
        
        for k in tqdm(k_range, desc="Testing k values"):
            logger.info(f"Testing k={k}")
            
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(features)
            
            inertias.append(kmeans.inertia_)
            
            # Calculate silhouette score (sample if too large)
            if len(features) > 10000:
                sample_idx = np.random.choice(len(features), 10000, replace=False)
                sil_score = silhouette_score(features[sample_idx], labels[sample_idx])
            else:
                sil_score = silhouette_score(features, labels)
            
            silhouette_scores.append(sil_score)
            logger.info(f"k={k}: inertia={kmeans.inertia_:.2e}, silhouette={sil_score:.3f}")
        
        self.elbow_results = {
            'k_values': k_range,
            'inertias': inertias,
            'silhouette_scores': silhouette_scores
        }
        
        # Find elbow point
        self.optimal_k = self._find_elbow_point(k_range, inertias)
        logger.info(f"Optimal k determined: {self.optimal_k}")
        
        # Plot elbow curve
        self._plot_elbow_analysis()
        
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
        
        logger.info("Elbow analysis plots saved")
    
    def perform_umap(self, n_neighbors=15, min_dist=0.1, n_components=3, n_samples=100000):
        """Perform UMAP dimensionality reduction"""
        logger.info("Performing UMAP dimensionality reduction...")
        
        features = self.combined_features
        sample_info = self.sample_info
        
        # Sample if too large
        if len(features) > n_samples:
            logger.info(f"Sampling {n_samples} cells for UMAP")
            indices = np.random.choice(len(features), n_samples, replace=False)
            features = features[indices]
            sample_info = sample_info.iloc[indices].reset_index(drop=True)
        
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_components=n_components,
            random_state=42,
            verbose=True
        )
        
        start_time = time.time()
        self.umap_embedding = reducer.fit_transform(features)
        umap_time = time.time() - start_time
        
        logger.info(f"UMAP completed in {umap_time:.1f} seconds")
        logger.info(f"UMAP embedding shape: {self.umap_embedding.shape}")
        
        # Save UMAP results
        umap_df = pd.DataFrame({
            'umap_x': self.umap_embedding[:, 0],
            'umap_y': self.umap_embedding[:, 1],
            'umap_z': self.umap_embedding[:, 2] if n_components > 2 else 0
        })
        umap_df = pd.concat([sample_info, umap_df], axis=1)
        umap_df.to_csv(self.output_dir / 'umap_coordinates.csv', index=False)
        
        return self.umap_embedding
    
    def perform_clustering(self, k=None):
        """Perform K-means clustering with optimal k"""
        if k is None:
            k = self.optimal_k
        
        logger.info(f"Performing K-means clustering with k={k}")
        
        # Use UMAP embedding for clustering if available, otherwise raw features
        if self.umap_embedding is not None:
            features_for_clustering = self.umap_embedding
            logger.info("Using UMAP embedding for clustering")
        else:
            features_for_clustering = self.combined_features
            logger.info("Using raw features for clustering")
        
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        self.cluster_labels = kmeans.fit_predict(features_for_clustering)
        
        # Calculate clustering metrics
        silhouette_avg = silhouette_score(features_for_clustering, self.cluster_labels)
        logger.info(f"Silhouette score: {silhouette_avg:.3f}")
        
        # Save clustering results
        clustering_results = {
            'optimal_k': k,
            'silhouette_score': silhouette_avg,
            'cluster_labels': self.cluster_labels.tolist(),
            'cluster_centers': kmeans.cluster_centers_.tolist()
        }
        
        with open(self.output_dir / 'clustering_results.json', 'w') as f:
            json.dump(clustering_results, f, indent=2)
        
        return self.cluster_labels
    
    def generate_visualizations(self):
        """Generate comprehensive visualizations"""
        logger.info("Generating visualizations...")
        
        if self.umap_embedding is None or self.cluster_labels is None:
            logger.error("UMAP embedding or cluster labels not available")
            return
        
        # 3D UMAP visualization
        self._plot_3d_umap()
        
        # 2D projections
        self._plot_2d_projections()
        
        # Cluster size distribution
        self._plot_cluster_distribution()
        
        # Save final results
        self._save_final_results()
    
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
        
        # Log cluster statistics
        logger.info(f"Cluster statistics:")
        for cluster_id, count in zip(unique_clusters, counts):
            percentage = (count / len(self.cluster_labels)) * 100
            logger.info(f"  Cluster {cluster_id}: {count} cells ({percentage:.1f}%)")
    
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
        
        logger.info(f"Final results saved to {self.output_dir}")

def main():
    """Main execution function"""
    # Configuration
    features_dir = "/u/trinhvq/Documents/maxencepelloux/HE/THESIS_PANK_DEV/output/features/QuPath_MP_PDAC100"
    output_dir = "clustering_results_phase1"
    
    logger.info("Starting Phase 1 Clustering Analysis")
    logger.info("=" * 50)
    
    # Initialize analysis
    analysis = ClusteringAnalysis(features_dir, output_dir)
    
    try:
        # Step 1: Load and combine features
        features, sample_info = analysis.load_and_combine_features()
        
        # Step 2: Elbow method analysis
        optimal_k = analysis.elbow_method_analysis()
        
        # Step 3: UMAP dimensionality reduction
        umap_embedding = analysis.perform_umap()
        
        # Step 4: K-means clustering
        cluster_labels = analysis.perform_clustering(optimal_k)
        
        # Step 5: Generate visualizations
        analysis.generate_visualizations()
        
        logger.info("=" * 50)
        logger.info("Phase 1 Clustering Analysis COMPLETED")
        logger.info(f"Results saved in: {output_dir}")
        logger.info(f"Optimal number of clusters: {optimal_k}")
        logger.info(f"Total cells analyzed: {len(features)}")
        
    except Exception as e:
        logger.error(f"Error in analysis: {e}")
        raise

if __name__ == "__main__":
    main() 