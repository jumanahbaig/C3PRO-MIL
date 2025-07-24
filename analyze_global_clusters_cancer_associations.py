#!/usr/bin/env python3
"""
Global Clusters Cancer Association Analysis
Analysis of 43 global clusters from hierarchical pipeline for cancer vs no cancer associations

Features:
- UMAP projection with cancer/no cancer coloring
- Statistical significance testing (Chi-square, Fisher's exact)
- Cluster exclusivity analysis
- Interactive visualizations
- Comprehensive statistical reporting

Usage:
    python analyze_global_clusters_cancer_associations.py \
        --clustering-results ~/Downloads/global_clustering_GPU_fixed/final_clusters.csv \
        --output-dir cancer_association_analysis \
        --sample-for-umap 100000
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, fisher_exact
import argparse
from pathlib import Path
import json
import warnings
from collections import defaultdict
import time
warnings.filterwarnings('ignore')

# UMAP and visualization
try:
    from umap import UMAP
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("⚠️  UMAP not available - install with: pip install umap-learn")

try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("⚠️  Plotly not available - install with: pip install plotly")

def extract_diagnostic_from_filename(tile_filename):
    """Extract diagnostic category from tile filename"""
    if pd.isna(tile_filename) or tile_filename == '':
        return 'unknown'
    
    filename_str = str(tile_filename).lower()
    
    # Check for NO cancer patterns FIRST (to avoid matching "cancer" in "nocancer")
    if any(pattern in filename_str for pattern in ['nocancer100', 'nocancer200', 'nocancer']):
        return 'no_cancer'
    elif any(pattern in filename_str for pattern in ['cancer100', 'cancer200', 'cancer300', 'cancer']):
        return 'cancer'
    else:
        return 'unknown'

def extract_diagnostic_subtype(tile_filename):
    """Extract specific diagnostic subtype (100, 200, 300)"""
    if pd.isna(tile_filename):
        return 'unknown'
    
    filename_str = str(tile_filename).lower()
    
    if 'cancer100' in filename_str:
        return 'cancer_100'
    elif 'cancer200' in filename_str:
        return 'cancer_200'
    elif 'cancer300' in filename_str:
        return 'cancer_300'
    elif 'nocancer100' in filename_str:
        return 'no_cancer_100'
    elif 'nocancer200' in filename_str:
        return 'no_cancer_200'
    else:
        return 'unknown'

def load_and_prepare_global_data(clustering_file):
    """Load global clustering results and extract diagnostic information"""
    print("📂 Loading global clustering results...")
    start_time = time.time()
    
    df = pd.read_csv(clustering_file)
    load_time = time.time() - start_time
    
    print(f"   ✅ Loaded in {load_time:.1f}s")
    print(f"   📊 Total cells: {len(df):,}")
    print(f"   📊 Columns: {list(df.columns)}")
    
    # Check required columns
    required_cols = ['global_cluster_id']
    
    # Handle different possible column names
    if 'global_cluster_id' in df.columns:
        cluster_col = 'global_cluster_id'
    elif 'cluster' in df.columns:
        cluster_col = 'cluster'
        df = df.rename(columns={'cluster': 'global_cluster_id'})
    else:
        raise ValueError("❌ No cluster column found! Expected 'global_cluster_id' or 'cluster'")
    
    # Find filename column
    filename_cols = ['tile_filename', 'filename', 'tile_path']
    filename_col = None
    for col in filename_cols:
        if col in df.columns:
            filename_col = col
            break
    
    if filename_col is None:
        raise ValueError(f"❌ No filename column found! Expected one of: {filename_cols}")
    
    print(f"   🎯 Using cluster column: '{cluster_col}' (renamed to 'global_cluster_id')")
    print(f"   🎯 Using filename column: '{filename_col}'")
    
    # Extract diagnostic information
    print("\n🔍 Extracting diagnostic information...")
    df['diagnostic'] = df[filename_col].apply(extract_diagnostic_from_filename)
    df['diagnostic_subtype'] = df[filename_col].apply(extract_diagnostic_subtype)
    
    # Display diagnostic distribution
    diagnostic_counts = df['diagnostic'].value_counts()
    print(f"   📊 Diagnostic distribution:")
    for diag, count in diagnostic_counts.items():
        percentage = (count / len(df)) * 100
        print(f"      {diag}: {count:,} cells ({percentage:.1f}%)")
    
    # Display subtype distribution
    subtype_counts = df['diagnostic_subtype'].value_counts()
    print(f"\n   📊 Diagnostic subtype distribution:")
    for subtype, count in subtype_counts.items():
        percentage = (count / len(df)) * 100
        print(f"      {subtype}: {count:,} cells ({percentage:.1f}%)")
    
    # Display cluster distribution
    cluster_counts = df['global_cluster_id'].value_counts().sort_index()
    print(f"\n   📊 Global clusters found: {df['global_cluster_id'].nunique()}")
    print(f"   📊 Cluster range: {df['global_cluster_id'].min()} - {df['global_cluster_id'].max()}")
    print(f"   📊 Largest cluster: {cluster_counts.max():,} cells")
    print(f"   📊 Smallest cluster: {cluster_counts.min():,} cells")
    
    # Filter out unknown diagnostics
    df_filtered = df[df['diagnostic'] != 'unknown'].copy()
    
    print(f"\n   ✅ Filtered data: {len(df_filtered):,} cells with known diagnosis")
    print(f"   📊 Diagnostic split: Cancer {(df_filtered['diagnostic'] == 'cancer').sum():,} | No Cancer {(df_filtered['diagnostic'] == 'no_cancer').sum():,}")
    
    return df_filtered

def load_cluster_centroids(centroids_file):
    """Load pre-computed cluster centroids for UMAP projection"""
    print(f"\n📂 Loading cluster centroids from {centroids_file}...")
    
    try:
        with open(centroids_file, 'r') as f:
            centroids_data = json.load(f)
        
        # Convert to DataFrame
        centroids_list = []
        for cluster_id, centroid in centroids_data.items():
            centroids_list.append({
                'global_cluster_id': int(cluster_id),
                'centroid': np.array(centroid)
            })
        
        centroids_df = pd.DataFrame(centroids_list)
        print(f"   ✅ Loaded centroids for {len(centroids_df)} clusters")
        print(f"   📊 Feature dimensions: {len(centroids_list[0]['centroid'])}")
        
        return centroids_df
        
    except Exception as e:
        print(f"   ❌ Failed to load centroids: {e}")
        return None

def perform_umap_projection(centroids_df, df_summary, n_neighbors=15, min_dist=0.1):
    """Perform UMAP projection on cluster centroids"""
    if not UMAP_AVAILABLE:
        print("   ⚠️  UMAP not available - skipping projection")
        return None, None
    
    print(f"\n🗺️  Performing UMAP projection on cluster centroids...")
    print(f"   📊 Projecting {len(centroids_df)} cluster centroids")
    print(f"   📊 Feature dimensions: {len(centroids_df.iloc[0]['centroid'])}")
    
    # Extract centroid features
    feature_matrix = np.vstack(centroids_df['centroid'].values)
    
    # Fit UMAP
    start_time = time.time()
    umap_reducer = UMAP(
        n_components=2,
        n_neighbors=min(n_neighbors, len(centroids_df)-1),
        min_dist=min_dist,
        random_state=42
    )
    
    embedding_2d = umap_reducer.fit_transform(feature_matrix)
    umap_time = time.time() - start_time
    
    print(f"   ✅ UMAP completed in {umap_time:.1f}s")
    
    # Create results DataFrame
    umap_results = centroids_df.copy()
    umap_results['umap_1'] = embedding_2d[:, 0]
    umap_results['umap_2'] = embedding_2d[:, 1]
    
    # Merge with cluster summary statistics
    umap_results = umap_results.merge(df_summary, on='global_cluster_id', how='left')
    
    return umap_results, umap_reducer

def calculate_cluster_statistics(df):
    """Calculate comprehensive statistics for each cluster"""
    print(f"\n📊 Calculating cluster statistics...")
    
    # Group by cluster and diagnostic
    cluster_stats = []
    
    for cluster_id in sorted(df['global_cluster_id'].unique()):
        cluster_data = df[df['global_cluster_id'] == cluster_id]
        
        # Basic stats
        total_cells = len(cluster_data)
        
        # Diagnostic distribution
        diag_counts = cluster_data['diagnostic'].value_counts()
        cancer_count = diag_counts.get('cancer', 0)
        no_cancer_count = diag_counts.get('no_cancer', 0)
        
        # Proportions
        cancer_prop = cancer_count / total_cells if total_cells > 0 else 0
        no_cancer_prop = no_cancer_count / total_cells if total_cells > 0 else 0
        
        # Enrichment classification
        if cancer_prop > 0.7:
            enrichment = 'cancer_exclusive'
        elif no_cancer_prop > 0.7:
            enrichment = 'no_cancer_exclusive'
        elif cancer_prop > 0.6:
            enrichment = 'cancer_enriched'
        elif no_cancer_prop > 0.6:
            enrichment = 'no_cancer_enriched'
        else:
            enrichment = 'mixed'
        
        # Subtype distribution
        subtype_counts = cluster_data['diagnostic_subtype'].value_counts()
        dominant_subtype = subtype_counts.index[0] if len(subtype_counts) > 0 else 'unknown'
        
        cluster_stats.append({
            'global_cluster_id': cluster_id,
            'total_cells': total_cells,
            'cancer_count': cancer_count,
            'no_cancer_count': no_cancer_count,
            'cancer_proportion': cancer_prop,
            'no_cancer_proportion': no_cancer_prop,
            'enrichment_category': enrichment,
            'dominant_subtype': dominant_subtype,
            'diversity_score': 1 - max(cancer_prop, no_cancer_prop)  # How mixed the cluster is
        })
    
    stats_df = pd.DataFrame(cluster_stats)
    
    # Display enrichment summary
    enrichment_counts = stats_df['enrichment_category'].value_counts()
    print(f"   📈 Cluster enrichment categories:")
    for category, count in enrichment_counts.items():
        print(f"      {category}: {count} clusters")
    
    return stats_df

def perform_statistical_tests(df, alpha=0.05):
    """Perform statistical tests for cluster-diagnostic associations"""
    print(f"\n🔬 Performing statistical tests...")
    
    # Create contingency table
    contingency_table = pd.crosstab(df['diagnostic'], df['global_cluster_id'])
    
    # Overall chi-square test
    chi2_overall, p_overall, dof, expected = chi2_contingency(contingency_table)
    
    print(f"   📊 Overall association test:")
    print(f"      χ² = {chi2_overall:.3f}, p = {p_overall:.2e}, dof = {dof}")
    print(f"      {'✅ SIGNIFICANT' if p_overall < alpha else '❌ Not significant'} global association")
    
    # Individual cluster tests
    test_results = []
    
    for cluster_id in sorted(contingency_table.columns):
        # Create 2x2 table for this cluster vs all others
        cluster_counts = contingency_table[cluster_id]
        other_counts = contingency_table.drop(columns=[cluster_id]).sum(axis=1)
        
        # 2x2 contingency table
        table_2x2 = pd.DataFrame({
            'cluster': cluster_counts,
            'other': other_counts
        })
        
        try:
            # Chi-square test
            chi2, p_chi2, dof, expected = chi2_contingency(table_2x2)
            
            # Fisher's exact test (more appropriate for small samples)
            if 'cancer' in table_2x2.index and 'no_cancer' in table_2x2.index:
                a = table_2x2.loc['cancer', 'cluster']
                b = table_2x2.loc['cancer', 'other'] 
                c = table_2x2.loc['no_cancer', 'cluster']
                d = table_2x2.loc['no_cancer', 'other']
                
                # Fisher's exact test
                odds_ratio, p_fisher = fisher_exact([[a, b], [c, d]])
                
                # Effect size (Cramer's V)
                n = table_2x2.sum().sum()
                cramers_v = np.sqrt(chi2 / (n * (min(table_2x2.shape) - 1)))
                
                # Calculate proportions
                cancer_total = table_2x2.loc['cancer'].sum()
                no_cancer_total = table_2x2.loc['no_cancer'].sum()
                
                cancer_prop = a / cancer_total if cancer_total > 0 else 0
                no_cancer_prop = c / no_cancer_total if no_cancer_total > 0 else 0
                
                test_results.append({
                    'global_cluster_id': cluster_id,
                    'chi2_statistic': chi2,
                    'p_chi2': p_chi2,
                    'p_fisher': p_fisher,
                    'odds_ratio': odds_ratio,
                    'cramers_v': cramers_v,
                    'cancer_proportion': cancer_prop,
                    'no_cancer_proportion': no_cancer_prop,
                    'enriched_in': 'cancer' if cancer_prop > no_cancer_prop else 'no_cancer',
                    'significant_chi2': p_chi2 < alpha,
                    'significant_fisher': p_fisher < alpha,
                    'cancer_cells': int(a),
                    'no_cancer_cells': int(c),
                    'total_cells': int(a + c)
                })
        
        except Exception as e:
            print(f"   ⚠️  Error testing cluster {cluster_id}: {e}")
            continue
    
    results_df = pd.DataFrame(test_results)
    
    if len(results_df) > 0:
        # Multiple testing correction (Bonferroni)
        results_df['p_chi2_bonferroni'] = results_df['p_chi2'] * len(results_df)
        results_df['p_fisher_bonferroni'] = results_df['p_fisher'] * len(results_df)
        results_df['p_chi2_bonferroni'] = results_df['p_chi2_bonferroni'].clip(upper=1.0)
        results_df['p_fisher_bonferroni'] = results_df['p_fisher_bonferroni'].clip(upper=1.0)
        
        results_df['significant_chi2_bonferroni'] = results_df['p_chi2_bonferroni'] < alpha
        results_df['significant_fisher_bonferroni'] = results_df['p_fisher_bonferroni'] < alpha
        
        # Sort by Fisher's exact p-value (more reliable for small samples)
        results_df = results_df.sort_values('p_fisher')
        
        # Summary statistics
        sig_chi2 = results_df['significant_chi2'].sum()
        sig_fisher = results_df['significant_fisher'].sum() 
        sig_chi2_bonf = results_df['significant_chi2_bonferroni'].sum()
        sig_fisher_bonf = results_df['significant_fisher_bonferroni'].sum()
        
        print(f"\n   📊 Significance summary:")
        print(f"      Chi-square (p < {alpha}): {sig_chi2}/{len(results_df)} clusters")
        print(f"      Fisher's exact (p < {alpha}): {sig_fisher}/{len(results_df)} clusters")
        print(f"      Chi-square (Bonferroni): {sig_chi2_bonf}/{len(results_df)} clusters")
        print(f"      Fisher's exact (Bonferroni): {sig_fisher_bonf}/{len(results_df)} clusters")
        
        # Show top significant results
        significant_results = results_df[results_df['significant_fisher']].head(10)
        if len(significant_results) > 0:
            print(f"\n   🎯 Top significant clusters (Fisher's exact):")
            for _, row in significant_results.iterrows():
                enrichment = "🔴" if row['enriched_in'] == 'cancer' else "🔵"
                print(f"      {enrichment} Cluster {row['global_cluster_id']:2d}: p={row['p_fisher']:.2e}, OR={row['odds_ratio']:.2f}, {row['enriched_in']}")
    
    return results_df, chi2_overall, p_overall

def create_comprehensive_visualizations(df, umap_results, stats_df, test_results, output_dir):
    """Create comprehensive visualizations"""
    print(f"\n🎨 Creating visualizations...")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    
    # 1. UMAP projection with cancer/no cancer coloring
    if umap_results is not None:
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        
        # 1a. UMAP colored by enrichment category
        ax1 = axes[0, 0]
        enrichment_colors = {
            'cancer_exclusive': '#d62728',
            'cancer_enriched': '#ff7f0e', 
            'mixed': '#2ca02c',
            'no_cancer_enriched': '#1f77b4',
            'no_cancer_exclusive': '#9467bd'
        }
        
        for category in umap_results['enrichment_category'].unique():
            if pd.notna(category):
                mask = umap_results['enrichment_category'] == category
                ax1.scatter(umap_results[mask]['umap_1'], umap_results[mask]['umap_2'], 
                           c=enrichment_colors.get(category, 'gray'), 
                           label=category.replace('_', ' ').title(), 
                           s=100, alpha=0.8, edgecolors='black', linewidth=0.5)
        
        ax1.set_xlabel('UMAP 1')
        ax1.set_ylabel('UMAP 2')
        ax1.set_title('UMAP: Cluster Enrichment Categories')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # Add cluster labels
        for _, row in umap_results.iterrows():
            ax1.annotate(f"C{row['global_cluster_id']}", 
                        (row['umap_1'], row['umap_2']), 
                        xytext=(3, 3), textcoords='offset points', 
                        fontsize=8, alpha=0.7)
        
        # 1b. UMAP colored by cluster size
        ax2 = axes[0, 1]
        scatter = ax2.scatter(umap_results['umap_1'], umap_results['umap_2'], 
                             c=umap_results['total_cells'], 
                             s=100, cmap='viridis', alpha=0.8, 
                             edgecolors='black', linewidth=0.5)
        
        ax2.set_xlabel('UMAP 1')
        ax2.set_ylabel('UMAP 2')
        ax2.set_title('UMAP: Cluster Sizes')
        plt.colorbar(scatter, ax=ax2, label='Number of Cells')
        ax2.grid(True, alpha=0.3)
        
        # 1c. UMAP colored by statistical significance
        ax3 = axes[1, 0]
        if test_results is not None and len(test_results) > 0:
            # Merge test results
            umap_with_stats = umap_results.merge(test_results[['global_cluster_id', 'p_fisher', 'significant_fisher']], 
                                               on='global_cluster_id', how='left')
            
            sig_colors = ['red' if sig else 'lightgray' for sig in umap_with_stats['significant_fisher']]
            ax3.scatter(umap_with_stats['umap_1'], umap_with_stats['umap_2'], 
                       c=sig_colors, s=100, alpha=0.8, 
                       edgecolors='black', linewidth=0.5)
            
            ax3.set_title('UMAP: Statistical Significance (Fisher\'s Exact)')
        else:
            ax3.text(0.5, 0.5, 'Statistical tests not available', 
                    transform=ax3.transAxes, ha='center', va='center')
            ax3.set_title('UMAP: Statistical Significance')
        
        ax3.set_xlabel('UMAP 1')
        ax3.set_ylabel('UMAP 2')
        ax3.grid(True, alpha=0.3)
        
        # 1d. UMAP colored by cancer proportion
        ax4 = axes[1, 1]
        scatter2 = ax4.scatter(umap_results['umap_1'], umap_results['umap_2'], 
                              c=umap_results['cancer_proportion'], 
                              s=100, cmap='RdBu_r', vmin=0, vmax=1, alpha=0.8,
                              edgecolors='black', linewidth=0.5)
        
        ax4.set_xlabel('UMAP 1')
        ax4.set_ylabel('UMAP 2')
        ax4.set_title('UMAP: Cancer Proportion')
        plt.colorbar(scatter2, ax=ax4, label='Cancer Proportion')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path / 'umap_comprehensive_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 2. Cluster statistics overview
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 2a. Enrichment category distribution
    ax1 = axes[0, 0]
    enrichment_counts = stats_df['enrichment_category'].value_counts()
    colors = [enrichment_colors.get(cat, 'gray') for cat in enrichment_counts.index]
    bars = ax1.bar(range(len(enrichment_counts)), enrichment_counts.values, color=colors)
    ax1.set_xticks(range(len(enrichment_counts)))
    ax1.set_xticklabels([cat.replace('_', '\n') for cat in enrichment_counts.index], rotation=45)
    ax1.set_ylabel('Number of Clusters')
    ax1.set_title('Cluster Enrichment Categories')
    
    # Add value labels
    for bar, count in zip(bars, enrichment_counts.values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                str(count), ha='center', va='bottom')
    
    # 2b. Cluster size distribution
    ax2 = axes[0, 1]
    ax2.hist(stats_df['total_cells'], bins=20, alpha=0.7, color='steelblue', edgecolor='black')
    ax2.set_xlabel('Number of Cells')
    ax2.set_ylabel('Number of Clusters')
    ax2.set_title('Cluster Size Distribution')
    ax2.grid(True, alpha=0.3)
    
    # 2c. Cancer proportion distribution
    ax3 = axes[0, 2]
    ax3.hist(stats_df['cancer_proportion'], bins=20, alpha=0.7, color='coral', edgecolor='black')
    ax3.set_xlabel('Cancer Proportion')
    ax3.set_ylabel('Number of Clusters')
    ax3.set_title('Cancer Proportion Distribution')
    ax3.grid(True, alpha=0.3)
    
    # 2d. Statistical significance results
    if test_results is not None and len(test_results) > 0:
        ax4 = axes[1, 0]
        sig_counts = pd.Series({
            'Chi-square': test_results['significant_chi2'].sum(),
            'Fisher exact': test_results['significant_fisher'].sum(),
            'Chi-square (Bonf.)': test_results['significant_chi2_bonferroni'].sum(),
            'Fisher (Bonf.)': test_results['significant_fisher_bonferroni'].sum()
        })
        
        bars = ax4.bar(range(len(sig_counts)), sig_counts.values, 
                      color=['lightcoral', 'lightblue', 'darkred', 'darkblue'])
        ax4.set_xticks(range(len(sig_counts)))
        ax4.set_xticklabels(sig_counts.index, rotation=45)
        ax4.set_ylabel('Significant Clusters')
        ax4.set_title('Statistical Significance Summary')
        
        for bar, count in zip(bars, sig_counts.values):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    str(count), ha='center', va='bottom')
    
    # 2e. Odds ratio distribution
    if test_results is not None and len(test_results) > 0:
        ax5 = axes[1, 1]
        valid_or = test_results[test_results['odds_ratio'].notna() & 
                              (test_results['odds_ratio'] != np.inf) & 
                              (test_results['odds_ratio'] > 0) &
                              (test_results['odds_ratio'] != 0)]  # Also exclude 0
        
        if len(valid_or) > 0:
            log2_or = np.log2(valid_or['odds_ratio'])
            # Filter out infinite values after log transformation
            finite_log2_or = log2_or[np.isfinite(log2_or)]
            
            if len(finite_log2_or) > 0:
                ax5.hist(finite_log2_or, bins=15, alpha=0.7, 
                        color='lightgreen', edgecolor='black')
                ax5.axvline(x=0, color='red', linestyle='--', alpha=0.7, label='OR = 1')
                ax5.set_xlabel('log2(Odds Ratio)')
                ax5.set_ylabel('Number of Clusters')
                ax5.set_title('Odds Ratio Distribution')
                ax5.legend()
                ax5.grid(True, alpha=0.3)
            else:
                ax5.text(0.5, 0.5, 'No valid odds ratios for distribution', 
                        transform=ax5.transAxes, ha='center', va='center')
                ax5.set_title('Odds Ratio Distribution')
        else:
            ax5.text(0.5, 0.5, 'No valid odds ratios for distribution', 
                    transform=ax5.transAxes, ha='center', va='center')
            ax5.set_title('Odds Ratio Distribution')
    
    # 2f. P-value distribution
    if test_results is not None and len(test_results) > 0:
        ax6 = axes[1, 2]
        
        # Handle p-values = 0 (replace with very small value)
        p_values = test_results['p_fisher'].copy()
        p_values = p_values.replace(0, 1e-16)  # Replace 0 with very small value
        log_p_values = -np.log10(p_values)
        
        # Filter out infinite values
        finite_log_p = log_p_values[np.isfinite(log_p_values)]
        
        if len(finite_log_p) > 0:
            ax6.hist(finite_log_p, bins=15, alpha=0.7, 
                    color='gold', edgecolor='black')
            ax6.axvline(x=-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p = 0.05')
            ax6.set_xlabel('-log10(p-value)')
            ax6.set_ylabel('Number of Clusters')
            ax6.set_title('P-value Distribution (Fisher\'s Exact)')
            ax6.legend()
            ax6.grid(True, alpha=0.3)
        else:
            ax6.text(0.5, 0.5, 'No valid p-values for distribution', 
                    transform=ax6.transAxes, ha='center', va='center')
            ax6.set_title('P-value Distribution (Fisher\'s Exact)')
    
    plt.tight_layout()
    plt.savefig(output_path / 'cluster_statistics_overview.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Top significant clusters heatmap
    if test_results is not None and len(test_results) > 0:
        # Get top 20 most significant clusters
        top_clusters = test_results.nsmallest(20, 'p_fisher')
        
        if len(top_clusters) > 0:
            # Create heatmap data
            heatmap_data = []
            for _, cluster in top_clusters.iterrows():
                cluster_id = cluster['global_cluster_id']
                cluster_data = df[df['global_cluster_id'] == cluster_id]
                
                # Get subtype distribution
                subtype_counts = cluster_data['diagnostic_subtype'].value_counts()
                total = len(cluster_data)
                
                row_data = {
                    'Cluster': f"C{cluster_id}",
                    'Cancer 100': subtype_counts.get('cancer_100', 0) / total,
                    'Cancer 200': subtype_counts.get('cancer_200', 0) / total,
                    'Cancer 300': subtype_counts.get('cancer_300', 0) / total,
                    'No Cancer 100': subtype_counts.get('no_cancer_100', 0) / total,
                    'No Cancer 200': subtype_counts.get('no_cancer_200', 0) / total,
                    'p-value': cluster['p_fisher']
                }
                heatmap_data.append(row_data)
            
            heatmap_df = pd.DataFrame(heatmap_data).set_index('Cluster')
            
            # Create heatmap
            plt.figure(figsize=(12, max(8, len(top_clusters) * 0.4)))
            
            # Separate data and p-values
            proportion_cols = ['Cancer 100', 'Cancer 200', 'Cancer 300', 'No Cancer 100', 'No Cancer 200']
            proportions_data = heatmap_df[proportion_cols]
            
            sns.heatmap(proportions_data, annot=True, fmt='.2f', cmap='RdBu_r', 
                       center=0.5, cbar_kws={'label': 'Proportion'})
            
            plt.title('Top Significant Clusters: Diagnostic Subtype Proportions')
            plt.ylabel('Clusters (sorted by significance)')
            plt.xlabel('Diagnostic Subtypes')
            plt.tight_layout()
            plt.savefig(output_path / 'top_significant_clusters_heatmap.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    print(f"   ✅ Visualizations saved to {output_path}")

def create_interactive_plotly_visualizations(umap_results, df, test_results, output_dir):
    """Create interactive Plotly visualizations"""
    if not PLOTLY_AVAILABLE:
        print("   ⚠️  Plotly not available - skipping interactive visualizations")
        return
    
    print(f"\n🌐 Creating interactive Plotly visualizations...")
    
    output_path = Path(output_dir)
    
    # Merge all data for comprehensive interactive plot
    if test_results is not None and len(test_results) > 0:
        plot_data = umap_results.merge(test_results[['global_cluster_id', 'p_fisher', 'odds_ratio', 'significant_fisher']], 
                                     on='global_cluster_id', how='left')
    else:
        plot_data = umap_results.copy()
        plot_data['p_fisher'] = np.nan
        plot_data['odds_ratio'] = np.nan
        plot_data['significant_fisher'] = False
    
    # Create interactive UMAP plot
    fig = go.Figure()
    
    # Color by enrichment category
    enrichment_colors = {
        'cancer_exclusive': '#d62728',
        'cancer_enriched': '#ff7f0e', 
        'mixed': '#2ca02c',
        'no_cancer_enriched': '#1f77b4',
        'no_cancer_exclusive': '#9467bd'
    }
    
    for category in plot_data['enrichment_category'].unique():
        if pd.notna(category):
            mask = plot_data['enrichment_category'] == category
            category_data = plot_data[mask]
            
            # Create hover text
            hover_text = []
            for _, row in category_data.iterrows():
                text = f"<b>Cluster {row['global_cluster_id']}</b><br>"
                text += f"Total cells: {row['total_cells']:,}<br>"
                text += f"Cancer: {row['cancer_proportion']:.1%}<br>"
                text += f"No Cancer: {row['no_cancer_proportion']:.1%}<br>"
                text += f"Category: {row['enrichment_category']}<br>"
                if not pd.isna(row['p_fisher']):
                    text += f"p-value: {row['p_fisher']:.2e}<br>"
                    text += f"Odds Ratio: {row['odds_ratio']:.2f}<br>"
                    text += f"Significant: {'Yes' if row['significant_fisher'] else 'No'}"
                hover_text.append(text)
            
            # Scale marker sizes properly
            sizes = category_data['total_cells'] / 1000
            sizes = np.clip(sizes, 8, 30)  # Clip sizes between 8 and 30
            
            fig.add_trace(go.Scatter(
                x=category_data['umap_1'],
                y=category_data['umap_2'],
                mode='markers+text',
                name=category.replace('_', ' ').title(),
                marker=dict(
                    color=enrichment_colors.get(category, 'gray'),
                    size=sizes,
                    sizemin=8,
                    line=dict(width=1, color='black'),
                    opacity=0.8
                ),
                text=[f"C{cid}" for cid in category_data['global_cluster_id']],
                textposition="middle center",
                textfont=dict(size=8, color='white'),
                hovertemplate='%{hovertext}<extra></extra>',
                hovertext=hover_text
            ))
    
    fig.update_layout(
        title="Interactive UMAP: Global Clusters - Cancer vs No Cancer Analysis",
        xaxis_title="UMAP 1",
        yaxis_title="UMAP 2",
        width=1000,
        height=700,
        showlegend=True
    )
    
    # Save interactive plot
    fig.write_html(output_path / 'interactive_umap_analysis.html')
    
    print(f"   ✅ Interactive visualization saved: {output_path / 'interactive_umap_analysis.html'}")

def save_comprehensive_results(df, stats_df, test_results, umap_results, output_dir):
    """Save all analysis results"""
    print(f"\n💾 Saving comprehensive results...")
    
    output_path = Path(output_dir)
    
    # Main results
    if test_results is not None:
        test_results.to_csv(output_path / 'cluster_cancer_associations.csv', index=False)
    
    stats_df.to_csv(output_path / 'cluster_statistics.csv', index=False)
    
    if umap_results is not None:
        umap_results.to_csv(output_path / 'cluster_umap_projections.csv', index=False)
    
    # Summary report
    summary = {
        'analysis_date': pd.Timestamp.now().isoformat(),
        'total_cells_analyzed': len(df),
        'total_clusters': df['global_cluster_id'].nunique(),
        'diagnostic_distribution': df['diagnostic'].value_counts().to_dict(),
        'subtype_distribution': df['diagnostic_subtype'].value_counts().to_dict(),
        'cluster_enrichment_summary': stats_df['enrichment_category'].value_counts().to_dict()
    }
    
    if test_results is not None and len(test_results) > 0:
        summary.update({
            'statistical_summary': {
                'significant_clusters_fisher': int(test_results['significant_fisher'].sum()),
                'significant_clusters_fisher_bonferroni': int(test_results['significant_fisher_bonferroni'].sum()),
                'cancer_enriched_significant': test_results[
                    (test_results['enriched_in'] == 'cancer') & test_results['significant_fisher']
                ]['global_cluster_id'].tolist(),
                'no_cancer_enriched_significant': test_results[
                    (test_results['enriched_in'] == 'no_cancer') & test_results['significant_fisher']
                ]['global_cluster_id'].tolist()
            }
        })
    
    with open(output_path / 'analysis_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"   ✅ Results saved to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Global Clusters Cancer Association Analysis")
    parser.add_argument('--clustering-results', required=True, help='Path to final_clusters.csv')
    parser.add_argument('--centroids-file', help='Path to cluster centroids JSON (auto-detected if not specified)')
    parser.add_argument('--output-dir', default='cancer_association_analysis', help='Output directory')
    parser.add_argument('--sample-for-umap', type=int, help='Sample size for UMAP (for speed), leave empty to use cluster centroids')
    parser.add_argument('--alpha', type=float, default=0.05, help='Significance level (default: 0.05)')
    parser.add_argument('--umap-neighbors', type=int, default=15, help='UMAP n_neighbors parameter')
    parser.add_argument('--umap-min-dist', type=float, default=0.1, help='UMAP min_dist parameter')
    
    args = parser.parse_args()
    
    print("="*80)
    print("🔬 GLOBAL CLUSTERS CANCER ASSOCIATION ANALYSIS")
    print("="*80)
    print(f"Clustering results: {args.clustering_results}")
    print(f"Output directory: {args.output_dir}")
    print(f"Significance level: {args.alpha}")
    if args.sample_for_umap:
        print(f"UMAP sampling: {args.sample_for_umap:,} cells")
    else:
        print(f"UMAP mode: Cluster centroids")
    print("="*80)
    
    start_time = time.time()
    
    # Step 1: Load and prepare data
    df = load_and_prepare_global_data(args.clustering_results)
    
    # Step 2: Calculate cluster statistics
    stats_df = calculate_cluster_statistics(df)
    
    # Step 3: Perform statistical tests
    test_results, chi2_overall, p_overall = perform_statistical_tests(df, args.alpha)
    
    # Step 4: Load centroids and perform UMAP projection
    umap_results = None
    if args.centroids_file:
        centroids_file = args.centroids_file
    else:
        # Auto-detect centroids file
        clustering_dir = Path(args.clustering_results).parent
        possible_centroids = [
            clustering_dir / 'cluster_centroids_detailed.json',
            clustering_dir / 'global_cluster_centroids.json'
        ]
        
        centroids_file = None
        for cf in possible_centroids:
            if cf.exists():
                centroids_file = cf
                break
    
    if centroids_file and Path(centroids_file).exists():
        centroids_df = load_cluster_centroids(centroids_file)
        if centroids_df is not None:
            umap_results, umap_reducer = perform_umap_projection(centroids_df, stats_df, 
                                                               args.umap_neighbors, args.umap_min_dist)
    else:
        print(f"   ⚠️  Centroids file not found - skipping UMAP projection")
    
    # Step 5: Create visualizations
    create_comprehensive_visualizations(df, umap_results, stats_df, test_results, args.output_dir)
    
    # Step 6: Create interactive visualizations
    if umap_results is not None:
        create_interactive_plotly_visualizations(umap_results, df, test_results, args.output_dir)
    
    # Step 7: Save results
    save_comprehensive_results(df, stats_df, test_results, umap_results, args.output_dir)
    
    total_time = time.time() - start_time
    
    print("\n" + "="*80)
    print("✅ CANCER ASSOCIATION ANALYSIS COMPLETED!")
    print("="*80)
    print(f"⏱️  Total time: {total_time/60:.1f} minutes")
    print(f"📁 Results saved to: {args.output_dir}")
    
    # Summary of key findings
    if test_results is not None and len(test_results) > 0:
        cancer_exclusive = stats_df[stats_df['enrichment_category'] == 'cancer_exclusive']
        no_cancer_exclusive = stats_df[stats_df['enrichment_category'] == 'no_cancer_exclusive']
        
        sig_cancer = test_results[
            (test_results['enriched_in'] == 'cancer') & test_results['significant_fisher']
        ]['global_cluster_id'].tolist()
        
        sig_no_cancer = test_results[
            (test_results['enriched_in'] == 'no_cancer') & test_results['significant_fisher']
        ]['global_cluster_id'].tolist()
        
        print(f"\n🎯 KEY FINDINGS:")
        print(f"   🔴 Cancer-exclusive clusters (>70%): {len(cancer_exclusive)} clusters")
        print(f"      Cluster IDs: {cancer_exclusive['global_cluster_id'].tolist()}")
        print(f"   🔵 No-cancer-exclusive clusters (>70%): {len(no_cancer_exclusive)} clusters")
        print(f"      Cluster IDs: {no_cancer_exclusive['global_cluster_id'].tolist()}")
        print(f"   📊 Significantly cancer-enriched: {len(sig_cancer)} clusters {sig_cancer}")
        print(f"   📊 Significantly no-cancer-enriched: {len(sig_no_cancer)} clusters {sig_no_cancer}")
        
        if umap_results is not None:
            print(f"\n🗺️  VISUALIZATION FILES:")
            print(f"   📊 Static plots: {args.output_dir}/umap_comprehensive_analysis.png")
            print(f"   🌐 Interactive: {args.output_dir}/interactive_umap_analysis.html")
    
    print("="*80)

if __name__ == "__main__":
    main() 