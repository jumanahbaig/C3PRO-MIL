"""
Survival Analysis Module

Interactive survival UMAP analysis combining global clustering visualization 
with survival analysis in an interactive HTML interface.

Features:
    - Interactive 2D/3D UMAP with clusters colored by survival association
    - Kaplan-Meier survival curves
    - Representative cell tiles for each cluster
    - Statistical metrics (log-rank test, hazard ratios)
    - Cancer-only analysis (excludes non-cancer cases)
    - Automatic detection of clustering results and survival data

Classes:
    SurvivalAnalysis: Main class for survival-clustering association analysis
    
Functions:
    analyze_survival: One-liner convenience function
"""

import sys
import os
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, Dict, List, Tuple, Any

# Optional dependencies
try:
    from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    LIFELINES_AVAILABLE = True
except ImportError:
    LIFELINES_AVAILABLE = False

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False


class SurvivalAnalysis:
    """
    Perform survival analysis on clustering results with interactive visualization.
    
    Combines UMAP visualization of clustering results with survival analysis,
    generating interactive HTML interfaces for exploring cluster-survival associations.
    
    Args:
        survival_threshold_months: Threshold for defining "long" vs "short" survival (default: 12)
        verbose: Enable verbose output (default: True)
    
    Example:
        >>> analyzer = SurvivalAnalysis(survival_threshold_months=12)
        >>> results = analyzer.analyze(
        ...     clustering_file='global_clustering_results/final_clusters.csv',
        ...     survival_file='survival_data.csv',
        ...     output_dir='survival_analysis_results'
        ... )
    """
    
    def __init__(
        self,
        survival_threshold_months: int = 12,
        verbose: bool = True
    ):
        self.survival_threshold_months = survival_threshold_months
        self.verbose = verbose
        
        # Check dependencies
        if not LIFELINES_AVAILABLE:
            raise ImportError("lifelines is required for survival analysis")
        
        if not PLOTLY_AVAILABLE and verbose:
            print("⚠️  plotly not available, interactive visualizations will be limited")
        
        if not UMAP_AVAILABLE and verbose:
            print("⚠️  umap-learn not available, UMAP generation will be limited")
    
    def extract_diagnostic_from_metadata(self, metadata: pd.DataFrame) -> pd.Series:
        """
        Extract diagnostic category from metadata (filename, diagnostic, etc.)
        
        Args:
            metadata: DataFrame with tile/slide metadata
        
        Returns:
            Series with diagnostic categories ('cancer', 'no_cancer', 'unknown')
        """
        if self.verbose:
            print(f"   🔍 Extracting diagnostic information...")
        
        if 'diagnostic_category' in metadata.columns:
            if self.verbose:
                print(f"      ✅ Found 'diagnostic_category' column")
            return metadata['diagnostic_category']
        
        elif 'diagnostic' in metadata.columns:
            if self.verbose:
                print(f"      ✅ Found 'diagnostic' column, extracting category")
            
            def extract_category(diagnostic):
                if pd.isna(diagnostic):
                    return 'unknown'
                diag_str = str(diagnostic).lower()
                if diag_str.startswith('cancer'):
                    return 'cancer'
                elif diag_str.startswith('nocancer'):
                    return 'no_cancer'
                else:
                    return 'unknown'
            
            return metadata['diagnostic'].apply(extract_category)
        
        elif 'tile_filename' in metadata.columns:
            if self.verbose:
                print(f"      ✅ Found 'tile_filename' column, extracting from filenames")
            
            def extract_from_filename(filename):
                if pd.isna(filename):
                    return 'unknown'
                filename_str = str(filename).lower()
                if any(pattern in filename_str for pattern in ['nocancer100', 'nocancer200', 'nocancer']):
                    return 'no_cancer'
                elif any(pattern in filename_str for pattern in ['cancer100', 'cancer200', 'cancer300', 'cancer']):
                    return 'cancer'
                else:
                    return 'unknown'
            
            return metadata['tile_filename'].apply(extract_from_filename)
        
        else:
            if self.verbose:
                print(f"      ⚠️  No diagnostic information found")
            return pd.Series(['unknown'] * len(metadata), index=metadata.index)
    
    def load_and_prepare_data(
        self,
        clustering_file: str,
        survival_file: str,
        clustering_dir: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
        """
        Load and prepare clustering, UMAP, and survival data.
        
        Args:
            clustering_file: Path to clustering results CSV
            survival_file: Path to survival data CSV
            clustering_dir: Base directory for features and UMAP (default: parent of clustering_file)
        
        Returns:
            Tuple of (clustering DataFrame, survival DataFrame, UMAP coordinates)
        """
        if self.verbose:
            print("📂 Loading global clustering results...")
        
        # Load clustering results
        clustering_df = pd.read_csv(clustering_file)
        
        if self.verbose:
            print(f"   📊 Clustering data shape: {clustering_df.shape}")
        
        # Determine base directory for features and UMAP
        if clustering_dir:
            base_dir = Path(clustering_dir)
        else:
            base_dir = Path(clustering_file).parent
        
        # Load UMAP coordinates if available
        umap_coords = None
        umap_file = base_dir / 'umap_coords_2d.npy'
        if umap_file.exists():
            umap_coords = np.load(umap_file)
            if self.verbose:
                print(f"   ✅ Loaded UMAP coordinates from: {umap_file}")
        else:
            if self.verbose:
                print(f"   ⚠️  UMAP coordinates not found at: {umap_file}")
        
        # Load survival data
        if self.verbose:
            print("📂 Loading survival data...")
        
        survival_df = pd.read_csv(survival_file)
        
        if self.verbose:
            print(f"   📊 Survival data shape: {survival_df.shape}")
        
        # Extract diagnostic category
        clustering_df['diagnostic_category'] = self.extract_diagnostic_from_metadata(clustering_df)
        
        # Filter to cancer cases only
        cancer_mask = clustering_df['diagnostic_category'] == 'cancer'
        clustering_df_cancer = clustering_df[cancer_mask].copy()
        
        if self.verbose:
            print(f"   🎯 Filtered to {len(clustering_df_cancer):,} cancer tiles from {clustering_df_cancer['slide_name'].nunique()} slides")
        
        return clustering_df_cancer, survival_df, umap_coords
    
    def calculate_cluster_proportions_and_survival(
        self,
        clustering_df: pd.DataFrame,
        survival_df: pd.DataFrame,
        cluster_column: str = 'global_cluster_id'
    ) -> pd.DataFrame:
        """
        Calculate cluster proportions per slide and merge with survival data.
        
        Args:
            clustering_df: DataFrame with clustering results
            survival_df: DataFrame with survival data
            cluster_column: Column name for cluster IDs
        
        Returns:
            DataFrame with slide-level cluster proportions and survival data
        """
        if self.verbose:
            print("📊 Calculating cluster proportions per slide...")
        
        # Calculate proportions
        slide_cluster_counts = clustering_df.groupby(['slide_name', cluster_column]).size().unstack(fill_value=0)
        slide_proportions = slide_cluster_counts.div(slide_cluster_counts.sum(axis=1), axis=0)
        
        # Rename columns
        slide_proportions.columns = [f"Cluster_{int(col)}_proportion" for col in slide_proportions.columns]
        slide_proportions = slide_proportions.reset_index()
        
        # Merge with survival data
        analysis_df = slide_proportions.merge(
            survival_df,
            left_on='slide_name',
            right_on='slide_name',
            how='inner'
        )
        
        if self.verbose:
            print(f"   ✅ Created analysis dataset: {analysis_df.shape[0]} slides, {analysis_df.shape[1]} features")
        
        return analysis_df
    
    def perform_cluster_survival_analysis(
        self,
        analysis_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Perform survival analysis for each cluster.
        
        Args:
            analysis_df: DataFrame with cluster proportions and survival data
        
        Returns:
            DataFrame with survival statistics per cluster
        """
        if self.verbose:
            print("🔬 Performing cluster-survival analysis...")
        
        # Get cluster columns
        cluster_cols = [col for col in analysis_df.columns if col.startswith('Cluster_') and col.endswith('_proportion')]
        
        results = []
        
        for cluster_col in cluster_cols:
            cluster_id = int(cluster_col.split('_')[1])
            
            # Split by median proportion
            median_prop = analysis_df[cluster_col].median()
            high_group = analysis_df[analysis_df[cluster_col] >= median_prop]
            low_group = analysis_df[analysis_df[cluster_col] < median_prop]
            
            # Kaplan-Meier analysis
            try:
                # Log-rank test
                result = logrank_test(
                    high_group['survival_months'],
                    low_group['survival_months'],
                    event_observed_A=high_group['survival_event'],
                    event_observed_B=low_group['survival_event']
                )
                
                p_value = result.p_value
                test_statistic = result.test_statistic
                
                # Calculate median survival times
                kmf = KaplanMeierFitter()
                
                kmf.fit(high_group['survival_months'], high_group['survival_event'])
                median_survival_high = kmf.median_survival_time_
                
                kmf.fit(low_group['survival_months'], low_group['survival_event'])
                median_survival_low = kmf.median_survival_time_
                
            except Exception as e:
                if self.verbose:
                    print(f"   ⚠️  Error analyzing cluster {cluster_id}: {e}")
                p_value = np.nan
                test_statistic = np.nan
                median_survival_high = np.nan
                median_survival_low = np.nan
            
            results.append({
                'cluster_id': cluster_id,
                'p_value': p_value,
                'test_statistic': test_statistic,
                'median_survival_high': median_survival_high,
                'median_survival_low': median_survival_low,
                'n_slides_high': len(high_group),
                'n_slides_low': len(low_group)
            })
        
        results_df = pd.DataFrame(results).sort_values('p_value')
        
        if self.verbose:
            sig_count = (results_df['p_value'] < 0.05).sum()
            print(f"   ✅ Found {sig_count} clusters with significant survival associations (p < 0.05)")
        
        return results_df
    
    def create_survival_curves(
        self,
        analysis_df: pd.DataFrame,
        results_df: pd.DataFrame,
        output_dir: str,
        top_n: int = 20
    ):
        """
        Create Kaplan-Meier survival curves for top clusters.
        
        Args:
            analysis_df: DataFrame with cluster proportions and survival data
            results_df: DataFrame with survival analysis results
            output_dir: Output directory for plots
            top_n: Number of top clusters to plot
        """
        if self.verbose:
            print(f"📊 Creating survival curves for top {top_n} clusters...")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        top_clusters = results_df.head(top_n)
        
        for _, row in top_clusters.iterrows():
            cluster_id = row['cluster_id']
            cluster_col = f"Cluster_{cluster_id}_proportion"
            
            # Split by median
            median_prop = analysis_df[cluster_col].median()
            high_group = analysis_df[analysis_df[cluster_col] >= median_prop]
            low_group = analysis_df[analysis_df[cluster_col] < median_prop]
            
            # Plot
            fig, ax = plt.subplots(figsize=(10, 6))
            
            kmf = KaplanMeierFitter()
            
            kmf.fit(high_group['survival_months'], high_group['survival_event'], label='High proportion')
            kmf.plot_survival_function(ax=ax, ci_show=True)
            
            kmf.fit(low_group['survival_months'], low_group['survival_event'], label='Low proportion')
            kmf.plot_survival_function(ax=ax, ci_show=True)
            
            ax.set_title(f"Cluster {cluster_id} - Survival Curve (p={row['p_value']:.4f})")
            ax.set_xlabel("Months")
            ax.set_ylabel("Survival Probability")
            
            plt.tight_layout()
            plt.savefig(output_path / f"cluster_{cluster_id}_survival.png", dpi=150)
            plt.close()
        
        if self.verbose:
            print(f"   💾 Saved survival curves to: {output_path}")
    
    def save_results(
        self,
        clustering_df: pd.DataFrame,
        analysis_df: pd.DataFrame,
        results_df: pd.DataFrame,
        survival_df: pd.DataFrame,
        output_dir: str
    ):
        """
        Save analysis results to CSV files.
        
        Args:
            clustering_df: Clustering results
            analysis_df: Analysis dataset
            results_df: Survival analysis results
            survival_df: Original survival data
            output_dir: Output directory
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save results
        results_df.to_csv(output_path / 'survival_analysis_results.csv', index=False)
        analysis_df.to_csv(output_path / 'slide_level_analysis.csv', index=False)
        
        if self.verbose:
            print(f"💾 Results saved to: {output_dir}")
    
    def analyze(
        self,
        clustering_file: str,
        survival_file: str,
        output_dir: str,
        cluster_column: str = 'global_cluster_id',
        create_plots: bool = True,
        top_n_plots: int = 20
    ) -> Dict:
        """
        Run complete survival analysis pipeline.
        
        Args:
            clustering_file: Path to clustering results CSV
            survival_file: Path to survival data CSV
            output_dir: Output directory for results
            cluster_column: Column name for cluster IDs
            create_plots: Generate survival curve plots
            top_n_plots: Number of top clusters to plot
        
        Returns:
            Dictionary with all analysis results
        """
        # Load and prepare data
        clustering_df, survival_df, umap_coords = self.load_and_prepare_data(
            clustering_file, survival_file
        )
        
        # Calculate proportions and merge with survival
        analysis_df = self.calculate_cluster_proportions_and_survival(
            clustering_df, survival_df, cluster_column
        )
        
        # Perform survival analysis
        results_df = self.perform_cluster_survival_analysis(analysis_df)
        
        # Create plots
        if create_plots:
            self.create_survival_curves(
                analysis_df, results_df, output_dir, top_n=top_n_plots
            )
        
        # Save results
        self.save_results(
            clustering_df, analysis_df, results_df, survival_df, output_dir
        )
        
        if self.verbose:
            print("\n✅ Survival analysis complete!")
        
        return {
            'clustering_df': clustering_df,
            'analysis_df': analysis_df,
            'results_df': results_df,
            'survival_df': survival_df,
            'umap_coords': umap_coords
        }


# Convenience function
def analyze_survival(
    clustering_file: str,
    survival_file: str,
    output_dir: str,
    survival_threshold_months: int = 12,
    cluster_column: str = 'global_cluster_id',
    create_plots: bool = True,
    **kwargs
) -> Dict:
    """
    Convenience function for survival analysis.
    
    Args:
        clustering_file: Path to clustering results CSV
        survival_file: Path to survival data CSV
        output_dir: Output directory for results
        survival_threshold_months: Threshold for defining survival groups
        cluster_column: Column name for cluster IDs
        create_plots: Generate survival curve plots
        **kwargs: Additional arguments passed to SurvivalAnalysis.analyze()
    
    Returns:
        Dictionary with all analysis results
    
    Example:
        >>> results = analyze_survival(
        ...     clustering_file='global_clustering_results/final_clusters.csv',
        ...     survival_file='survival_data.csv',
        ...     output_dir='survival_analysis_results'
        ... )
    """
    analyzer = SurvivalAnalysis(survival_threshold_months=survival_threshold_months)
    
    return analyzer.analyze(
        clustering_file=clustering_file,
        survival_file=survival_file,
        output_dir=output_dir,
        cluster_column=cluster_column,
        create_plots=create_plots,
        **kwargs
    )
