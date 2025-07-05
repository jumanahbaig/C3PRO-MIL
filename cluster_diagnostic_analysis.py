#!/usr/bin/env python3
"""
Cluster Diagnostic Analysis Script
Statistical analysis to identify clusters significantly associated with cancer vs no cancer

Usage:
    python cluster_diagnostic_analysis.py --clustering-results clustering_results.csv --output-dir diagnostic_analysis_results

Features:
    - Extracts diagnostic from tile_filename (Cancer100/200/300 vs NoCancer100/200)
    - Chi-square tests for cluster-diagnosis associations
    - Visualizations of cluster distributions by diagnosis
    - Comprehensive statistical reporting with multiple testing correction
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
from PIL import Image
import glob
import os
warnings.filterwarnings('ignore')

def extract_diagnostic_from_path(tile_filename):
    """Extract diagnostic from tile_filename path"""
    if pd.isna(tile_filename) or tile_filename == '':
        return 'unknown'
    
    filename_str = str(tile_filename).lower()
    
    # Check for NO cancer patterns FIRST (to avoid matching "cancer" in "nocancer")
    if any(pattern in filename_str for pattern in ['nocancer100', 'nocancer200']):
        return 'no_cancer'
    elif any(pattern in filename_str for pattern in ['cancer100', 'cancer200', 'cancer300']):
        return 'cancer'
    else:
        return 'unknown'

def load_and_prepare_data(clustering_file):
    """Load clustering results and extract diagnostic information"""
    print("📂 Loading clustering results...")
    
    df = pd.read_csv(clustering_file)
    
    print(f"   📊 Total rows: {len(df):,}")
    print(f"   📊 Columns: {list(df.columns)}")
    
    # Check for required columns
    if 'tile_filename' not in df.columns:
        raise ValueError("❌ 'tile_filename' column not found in clustering results!")
    
    if 'cluster' not in df.columns:
        raise ValueError("❌ 'cluster' column not found in clustering results!")
    
    # Extract diagnostic from tile_filename
    print("\n🔍 Extracting diagnostic from tile_filename...")
    df['diagnostic'] = df['tile_filename'].apply(extract_diagnostic_from_path)
    
    # Display diagnostic distribution
    diagnostic_counts = df['diagnostic'].value_counts()
    print(f"   📊 Diagnostic distribution:")
    for diag, count in diagnostic_counts.items():
        percentage = (count / len(df)) * 100
        print(f"      {diag}: {count:,} cells ({percentage:.1f}%)")
    
    # Filter out unknown diagnostics for analysis
    df_filtered = df[df['diagnostic'] != 'unknown'].copy()
    
    print(f"\n   ✅ Filtered data: {len(df_filtered):,} cells with known diagnosis")
    print(f"   📊 Unique clusters: {df_filtered['cluster'].nunique()}")
    
    return df_filtered

def calculate_cluster_proportions(df):
    """Calculate cluster proportions per diagnostic"""
    print("\n📊 Calculating cluster proportions per diagnostic...")
    
    # Create contingency table
    contingency_table = pd.crosstab(df['diagnostic'], df['cluster'])
    
    # Calculate proportions
    proportions = contingency_table.div(contingency_table.sum(axis=1), axis=0)
    
    print(f"   ✅ Contingency table shape: {contingency_table.shape}")
    print(f"   ✅ Clusters analyzed: {len(contingency_table.columns)}")
    
    return contingency_table, proportions

def perform_chi_square_analysis(contingency_table, alpha=0.05):
    """Perform chi-square tests for cluster-diagnosis associations"""
    print("\n🔬 Performing Chi-square Analysis...")
    
    results = []
    
    # Overall chi-square test
    chi2_overall, p_overall, dof, expected = chi2_contingency(contingency_table)
    
    print(f"   📊 Overall chi-square test:")
    print(f"      χ² = {chi2_overall:.3f}, p = {p_overall:.2e}, dof = {dof}")
    
    # Individual cluster tests (2x2 tables)
    for cluster in contingency_table.columns:
        # Create 2x2 table for this cluster vs all others
        cluster_counts = contingency_table[cluster]
        other_counts = contingency_table.drop(columns=[cluster]).sum(axis=1)
        
        # 2x2 contingency table
        table_2x2 = pd.DataFrame({
            'cluster': cluster_counts,
            'other': other_counts
        })
        
        # Perform chi-square test
        try:
            chi2, p_value, dof, expected = chi2_contingency(table_2x2)
            
            # Effect size (Cramer's V)
            n = table_2x2.sum().sum()
            cramers_v = np.sqrt(chi2 / (n * (min(table_2x2.shape) - 1)))
            
            # Odds ratio for cancer vs no_cancer
            if 'cancer' in table_2x2.index and 'no_cancer' in table_2x2.index:
                a = table_2x2.loc['cancer', 'cluster']
                b = table_2x2.loc['cancer', 'other']
                c = table_2x2.loc['no_cancer', 'cluster']
                d = table_2x2.loc['no_cancer', 'other']
                
                if b > 0 and d > 0:
                    odds_ratio = (a * d) / (b * c) if c > 0 else float('inf')
                else:
                    odds_ratio = float('inf')
            else:
                odds_ratio = None
            
            # Calculate proportions
            cancer_prop = table_2x2.loc['cancer', 'cluster'] / table_2x2.loc['cancer'].sum() if 'cancer' in table_2x2.index else 0
            no_cancer_prop = table_2x2.loc['no_cancer', 'cluster'] / table_2x2.loc['no_cancer'].sum() if 'no_cancer' in table_2x2.index else 0
            
            results.append({
                'cluster': cluster,
                'chi2_statistic': chi2,
                'p_value': p_value,
                'cramers_v': cramers_v,
                'odds_ratio': odds_ratio,
                'cancer_proportion': cancer_prop,
                'no_cancer_proportion': no_cancer_prop,
                'enriched_in': 'cancer' if cancer_prop > no_cancer_prop else 'no_cancer',
                'significant': p_value < alpha
            })
            
        except Exception as e:
            print(f"   ⚠️  Error analyzing cluster {cluster}: {e}")
            continue
    
    results_df = pd.DataFrame(results)
    
    if len(results_df) > 0:
        # Multiple testing correction (Bonferroni)
        results_df['p_value_bonferroni'] = results_df['p_value'] * len(results_df)
        results_df['p_value_bonferroni'] = results_df['p_value_bonferroni'].clip(upper=1.0)
        results_df['significant_bonferroni'] = results_df['p_value_bonferroni'] < alpha
        
        # Sort by p-value
        results_df = results_df.sort_values('p_value')
        
        print(f"\n   ✅ Significant associations (p < {alpha}): {results_df['significant'].sum()}")
        print(f"   ✅ Significant after Bonferroni correction: {results_df['significant_bonferroni'].sum()}")
        
        # Print top significant results
        significant_results = results_df[results_df['significant']].head(10)
        if len(significant_results) > 0:
            print(f"\n   🔍 Top significant clusters:")
            for _, row in significant_results.iterrows():
                enrichment = "↑" if row['enriched_in'] == 'cancer' else "↓"
                print(f"      Cluster {row['cluster']:2d}: p={row['p_value']:.2e} {enrichment} {row['enriched_in']} (OR={row['odds_ratio']:.2f})")
    
    return results_df, chi2_overall, p_overall

def create_comprehensive_visualizations(df, contingency_table, proportions, results_df, output_dir):
    """Create comprehensive visualizations"""
    print("\n🎨 Creating visualizations...")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8')
    
    # 1. Cluster proportions heatmap (rotated 90° - clusters as columns)
    plt.figure(figsize=(15, 6))
    sns.heatmap(proportions.T, annot=True, fmt='.3f', cmap='RdYlBu_r', 
                cbar_kws={'label': 'Proportion'})
    plt.title('Cluster Proportions by Diagnosis')
    plt.xlabel('Diagnosis')
    plt.ylabel('Cluster')
    plt.xticks(rotation=0)  # Keep diagnosis labels horizontal
    plt.tight_layout()
    plt.savefig(output_path / 'cluster_proportions_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Chi-square results volcano plot
    plt.figure(figsize=(12, 8))
    
    # Only create volcano plot if we have valid odds ratios
    if len(results_df) > 0 and results_df['odds_ratio'].notna().any():
        # Create volcano plot
        valid_data = results_df[results_df['odds_ratio'].notna() & (results_df['odds_ratio'] > 0) & (results_df['odds_ratio'] != np.inf)]
        
        if len(valid_data) > 0:
            x = np.log2(valid_data['odds_ratio'])
            y = -np.log10(valid_data['p_value'])
            
            # Color points by significance
            colors = ['red' if sig else 'gray' for sig in valid_data['significant']]
            
            plt.scatter(x, y, c=colors, alpha=0.7, s=50)
            
            # Add cluster labels for significant points
            for _, row in valid_data[valid_data['significant']].iterrows():
                plt.annotate(f"C{row['cluster']}", 
                            (np.log2(row['odds_ratio']), -np.log10(row['p_value'])),
                            xytext=(5, 5), textcoords='offset points', fontsize=9)
            
            plt.axhline(y=-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p = 0.05')
            plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
            plt.xlabel('log2(Odds Ratio)')
            plt.ylabel('-log10(p-value)')
            plt.title('Volcano Plot: Cluster Association with Cancer vs No Cancer')
            plt.legend()
            plt.grid(True, alpha=0.3)
        else:
            plt.text(0.5, 0.5, 'No valid odds ratios to display\n(insufficient data variation)', 
                    transform=plt.gca().transAxes, ha='center', va='center', fontsize=14)
            plt.title('Volcano Plot: Cluster Association with Cancer vs No Cancer')
    else:
        plt.text(0.5, 0.5, 'No statistical analysis possible\n(insufficient diagnostic variation)', 
                transform=plt.gca().transAxes, ha='center', va='center', fontsize=14)
        plt.title('Volcano Plot: Cluster Association with Cancer vs No Cancer')
    
    plt.tight_layout()
    plt.savefig(output_path / 'volcano_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Cluster distribution comparison
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Raw counts
    contingency_table.plot(kind='bar', ax=axes[0,0], rot=45)
    axes[0,0].set_title('Raw Cluster Counts by Diagnosis')
    axes[0,0].set_ylabel('Number of Cells')
    axes[0,0].legend(title='Cluster')
    
    # Proportions
    proportions.plot(kind='bar', ax=axes[0,1], rot=45)
    axes[0,1].set_title('Cluster Proportions by Diagnosis')
    axes[0,1].set_ylabel('Proportion')
    axes[0,1].legend(title='Cluster')
    
    # Top significant clusters
    if len(results_df) > 0:
        top_clusters = results_df.head(10)
        bars = axes[1,0].bar(range(len(top_clusters)), -np.log10(top_clusters['p_value']), 
                            color=['red' if sig else 'gray' for sig in top_clusters['significant']])
        axes[1,0].axhline(y=-np.log10(0.05), color='red', linestyle='--', alpha=0.7)
        axes[1,0].set_xlabel('Cluster')
        axes[1,0].set_ylabel('-log10(p-value)')
        axes[1,0].set_title('Top 10 Clusters by Significance')
        axes[1,0].set_xticks(range(len(top_clusters)))
        axes[1,0].set_xticklabels([f"C{c}" for c in top_clusters['cluster']], rotation=45)
        
        # Odds ratios
        valid_or = top_clusters[top_clusters['odds_ratio'].notna() & (top_clusters['odds_ratio'] != np.inf)]
        if len(valid_or) > 0:
            bars = axes[1,1].bar(range(len(valid_or)), valid_or['odds_ratio'], 
                                color=['red' if sig else 'gray' for sig in valid_or['significant']])
            axes[1,1].axhline(y=1, color='black', linestyle='--', alpha=0.7)
            axes[1,1].set_xlabel('Cluster')
            axes[1,1].set_ylabel('Odds Ratio')
            axes[1,1].set_title('Odds Ratios (Cancer vs No Cancer)')
            axes[1,1].set_xticks(range(len(valid_or)))
            axes[1,1].set_xticklabels([f"C{c}" for c in valid_or['cluster']], rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_path / 'comprehensive_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Diagnostic distribution overall
    plt.figure(figsize=(10, 6))
    diagnostic_counts = df['diagnostic'].value_counts()
    colors = ['lightcoral' if 'cancer' in d else 'lightblue' for d in diagnostic_counts.index]
    bars = plt.bar(diagnostic_counts.index, diagnostic_counts.values, color=colors)
    
    # Add value labels
    for bar, count in zip(bars, diagnostic_counts.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*max(diagnostic_counts.values),
                f'{count:,}', ha='center', va='bottom', fontsize=12)
    
    plt.xlabel('Diagnosis')
    plt.ylabel('Number of Cells')
    plt.title('Overall Diagnostic Distribution')
    plt.tight_layout()
    plt.savefig(output_path / 'diagnostic_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Visualizations saved to {output_path}")

def create_cluster_sample_visualizations(results_df, output_dir, cluster_samples_dir=None):
    """Create visualizations for top significant clusters with sample images"""
    print("\n🖼️  Creating cluster sample visualizations...")
    
    output_path = Path(output_dir)
    cluster_viz_dir = output_path / 'cluster_visualizations'
    cluster_viz_dir.mkdir(exist_ok=True)
    
    # Auto-detect cluster samples directory
    if cluster_samples_dir is None:
        possible_dirs = [
            Path.cwd() / 'output' / 'cluster_samples',
            Path.cwd() / 'cluster_samples',
            Path.cwd() / 'cluster_tile_samples', 
            Path.cwd() / 'Downloads' / 'cluster_samples',
            Path.cwd().parent / 'cluster_samples'
        ]
        
        for dir_path in possible_dirs:
            if dir_path.exists():
                cluster_samples_dir = dir_path
                break
    
    if cluster_samples_dir is None or not Path(cluster_samples_dir).exists():
        print(f"   ⚠️  Cluster samples directory not found. Skipping sample visualizations.")
        return
    
    cluster_samples_path = Path(cluster_samples_dir)
    print(f"   📁 Using cluster samples from: {cluster_samples_path}")
    
    # Get top 5 most significant clusters for each diagnosis
    top_clusters = {}
    
    if len(results_df) > 0:
        # Cancer-enriched clusters
        cancer_clusters = results_df[
            (results_df['enriched_in'] == 'cancer') & 
            (results_df['significant'])
        ].head(5)
        
        # No cancer-enriched clusters
        no_cancer_clusters = results_df[
            (results_df['enriched_in'] == 'no_cancer') & 
            (results_df['significant'])
        ].head(5)
        
        top_clusters['cancer'] = cancer_clusters
        top_clusters['no_cancer'] = no_cancer_clusters
        
        print(f"   🔴 Top cancer-enriched clusters: {len(cancer_clusters)}")
        print(f"   🔵 Top no-cancer-enriched clusters: {len(no_cancer_clusters)}")
    
    # Create visualizations for each significant cluster
    for diagnosis, clusters_df in top_clusters.items():
        if len(clusters_df) == 0:
            continue
            
        for _, cluster_row in clusters_df.iterrows():
            cluster_id = cluster_row['cluster']
            
            # Find cluster directory
            cluster_dir = cluster_samples_path / f"cluster_{cluster_id:02d}"
            
            if not cluster_dir.exists():
                print(f"   ⚠️  Cluster {cluster_id} samples not found in {cluster_dir}")
                continue
            
            # Get sample images
            image_files = list(cluster_dir.glob("*.jpg")) + list(cluster_dir.glob("*.png"))
            
            if len(image_files) == 0:
                print(f"   ⚠️  No images found for cluster {cluster_id}")
                continue
            
            # Create visualization
            _create_single_cluster_visualization(
                cluster_row, image_files, cluster_viz_dir, diagnosis
            )
    
    print(f"   ✅ Cluster sample visualizations saved to {cluster_viz_dir}")

def _create_single_cluster_visualization(cluster_row, image_files, output_dir, diagnosis):
    """Create a single cluster visualization with sample images and statistics"""
    
    cluster_id = cluster_row['cluster']
    
    # Limit to max 9 images for display
    display_images = image_files[:9]
    
    # Calculate grid size
    n_images = len(display_images)
    if n_images <= 3:
        grid_rows, grid_cols = 1, n_images
    elif n_images <= 6:
        grid_rows, grid_cols = 2, 3
    else:
        grid_rows, grid_cols = 3, 3
    
    # Create figure
    fig = plt.figure(figsize=(15, 10))
    
    # Title with statistics
    title = f"Cluster {cluster_id:02d} - {diagnosis.upper()} Enriched"
    if not pd.isna(cluster_row['p_value']):
        title += f"\np-value: {cluster_row['p_value']:.2e}"
    if not pd.isna(cluster_row['odds_ratio']) and cluster_row['odds_ratio'] != np.inf:
        title += f" | Odds Ratio: {cluster_row['odds_ratio']:.2f}"
    if not pd.isna(cluster_row['cancer_proportion']):
        title += f"\nCancer: {cluster_row['cancer_proportion']:.1%} | No Cancer: {cluster_row['no_cancer_proportion']:.1%}"
    
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    # Create grid for images
    gs = fig.add_gridspec(grid_rows + 1, grid_cols, 
                         height_ratios=[1] * grid_rows + [0.3], 
                         hspace=0.3, wspace=0.2)
    
    # Display images
    for i, img_path in enumerate(display_images):
        if i >= grid_rows * grid_cols:
            break
            
        row = i // grid_cols
        col = i % grid_cols
        
        ax = fig.add_subplot(gs[row, col])
        
        try:
            # Load and display image
            img = Image.open(img_path)
            ax.imshow(img)
            ax.axis('off')
            
            # Add filename as subtitle
            filename = img_path.name
            ax.set_title(filename, fontsize=8)
            
        except Exception as e:
            ax.text(0.5, 0.5, f'Error loading\n{img_path.name}', 
                   transform=ax.transAxes, ha='center', va='center')
            ax.axis('off')
    
    # Add statistics panel
    stats_ax = fig.add_subplot(gs[-1, :])
    stats_ax.axis('off')
    
    # Create statistics text
    stats_text = []
    if not pd.isna(cluster_row['chi2_statistic']):
        stats_text.append(f"χ² = {cluster_row['chi2_statistic']:.3f}")
    if not pd.isna(cluster_row['p_value']):
        stats_text.append(f"p-value = {cluster_row['p_value']:.2e}")
    if not pd.isna(cluster_row['p_value_bonferroni']):
        stats_text.append(f"p-value (Bonferroni) = {cluster_row['p_value_bonferroni']:.2e}")
    if not pd.isna(cluster_row['cramers_v']):
        stats_text.append(f"Cramer's V = {cluster_row['cramers_v']:.3f}")
    
    significance_text = "✅ SIGNIFICANT" if cluster_row['significant'] else "❌ Not significant"
    if 'significant_bonferroni' in cluster_row and cluster_row['significant_bonferroni']:
        significance_text += " (Bonferroni corrected)"
    
    stats_text.append(significance_text)
    
    # Display statistics
    full_stats = " | ".join(stats_text)
    stats_ax.text(0.5, 0.5, full_stats, transform=stats_ax.transAxes, 
                 ha='center', va='center', fontsize=12, 
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
    
    # Color code the plot border based on diagnosis
    border_color = 'red' if diagnosis == 'cancer' else 'blue'
    for spine in fig.patch.get_children():
        if hasattr(spine, 'set_edgecolor'):
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3)
    
    # Save plot
    output_file = output_dir / f"cluster_{cluster_id:02d}_{diagnosis}_samples.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"   🎨 Created visualization for Cluster {cluster_id} ({diagnosis})")

def create_single_cluster_viz_only(clustering_file, cluster_id, output_dir, cluster_samples_dir=None):
    """Create visualization for a single specific cluster only"""
    print(f"🎯 Creating visualization for Cluster {cluster_id} only...")
    
    # Load minimal data needed
    print("📂 Loading clustering results...")
    df = pd.read_csv(clustering_file)
    
    # Extract diagnostic
    print("🔍 Extracting diagnostic from tile_filename...")
    df['diagnostic'] = df['tile_filename'].apply(extract_diagnostic_from_path)
    df_filtered = df[df['diagnostic'] != 'unknown'].copy()
    
    # Calculate statistics for this cluster only
    print(f"📊 Calculating statistics for Cluster {cluster_id}...")
    
    # Create contingency table
    contingency_table = pd.crosstab(df_filtered['diagnostic'], df_filtered['cluster'])
    
    if cluster_id not in contingency_table.columns:
        print(f"❌ Cluster {cluster_id} not found in data!")
        print(f"   Available clusters: {sorted(contingency_table.columns.tolist())}")
        return
    
    # Calculate stats for this specific cluster
    cluster_counts = contingency_table[cluster_id]
    other_counts = contingency_table.drop(columns=[cluster_id]).sum(axis=1)
    
    # 2x2 contingency table
    table_2x2 = pd.DataFrame({
        'cluster': cluster_counts,
        'other': other_counts
    })
    
    try:
        from scipy.stats import chi2_contingency
        chi2, p_value, dof, expected = chi2_contingency(table_2x2)
        
        # Effect size (Cramer's V)
        n = table_2x2.sum().sum()
        cramers_v = np.sqrt(chi2 / (n * (min(table_2x2.shape) - 1)))
        
        # Odds ratio for cancer vs no_cancer
        if 'cancer' in table_2x2.index and 'no_cancer' in table_2x2.index:
            a = table_2x2.loc['cancer', 'cluster']
            b = table_2x2.loc['cancer', 'other']
            c = table_2x2.loc['no_cancer', 'cluster']
            d = table_2x2.loc['no_cancer', 'other']
            
            if b > 0 and d > 0:
                odds_ratio = (a * d) / (b * c) if c > 0 else float('inf')
            else:
                odds_ratio = float('inf')
        else:
            odds_ratio = None
        
        # Calculate proportions
        cancer_prop = table_2x2.loc['cancer', 'cluster'] / table_2x2.loc['cancer'].sum() if 'cancer' in table_2x2.index else 0
        no_cancer_prop = table_2x2.loc['no_cancer', 'cluster'] / table_2x2.loc['no_cancer'].sum() if 'no_cancer' in table_2x2.index else 0
        
        # Create cluster row data
        cluster_data = {
            'cluster': cluster_id,
            'chi2_statistic': chi2,
            'p_value': p_value,
            'cramers_v': cramers_v,
            'odds_ratio': odds_ratio,
            'cancer_proportion': cancer_prop,
            'no_cancer_proportion': no_cancer_prop,
            'enriched_in': 'cancer' if cancer_prop > no_cancer_prop else 'no_cancer',
            'significant': p_value < 0.05,
            'p_value_bonferroni': p_value,  # No correction for single test
            'significant_bonferroni': p_value < 0.05
        }
        
        print(f"   📊 Statistics for Cluster {cluster_id}:")
        print(f"      χ² = {chi2:.3f}, p = {p_value:.2e}")
        print(f"      Odds Ratio = {odds_ratio:.2f}")
        print(f"      Cancer: {cancer_prop:.1%}, No Cancer: {no_cancer_prop:.1%}")
        print(f"      Enriched in: {cluster_data['enriched_in']}")
        print(f"      Significant: {'✅ YES' if cluster_data['significant'] else '❌ NO'}")
        
    except Exception as e:
        print(f"❌ Error calculating statistics: {e}")
        return
    
    # Auto-detect cluster samples directory
    if cluster_samples_dir is None:
        possible_dirs = [
            Path.cwd() / 'output' / 'cluster_samples',
            Path.cwd() / 'cluster_samples',
            Path.cwd() / 'cluster_tile_samples', 
            Path.cwd() / 'Downloads' / 'cluster_samples',
            Path.cwd().parent / 'cluster_samples'
        ]
        
        for dir_path in possible_dirs:
            if dir_path.exists():
                cluster_samples_dir = dir_path
                break
    
    if cluster_samples_dir is None or not Path(cluster_samples_dir).exists():
        print(f"⚠️  Cluster samples directory not found. Cannot create visualization.")
        return
    
    cluster_samples_path = Path(cluster_samples_dir)
    print(f"📁 Using cluster samples from: {cluster_samples_path}")
    
    # Find cluster directory
    cluster_dir = cluster_samples_path / f"cluster_{cluster_id:02d}"
    
    if not cluster_dir.exists():
        print(f"❌ Cluster {cluster_id} samples not found in {cluster_dir}")
        return
    
    # Get sample images
    image_files = list(cluster_dir.glob("*.jpg")) + list(cluster_dir.glob("*.png"))
    
    if len(image_files) == 0:
        print(f"❌ No images found for cluster {cluster_id}")
        return
    
    print(f"🖼️  Found {len(image_files)} sample images")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create visualization
    diagnosis = cluster_data['enriched_in']
    _create_single_cluster_visualization(
        pd.Series(cluster_data), image_files, output_path, diagnosis
    )
    
    print(f"✅ Visualization created: {output_path}/cluster_{cluster_id:02d}_{diagnosis}_samples.png")

def create_all_clusters_visualizations(clustering_file, output_dir, cluster_samples_dir=None):
    """Create visualizations for ALL clusters"""
    print("\n🖼️  Creating visualizations for ALL clusters...")
    
    # Load data
    print("📂 Loading clustering results...")
    df = pd.read_csv(clustering_file)
    
    # Extract diagnostic
    print("🔍 Extracting diagnostic from tile_filename...")
    df['diagnostic'] = df['tile_filename'].apply(extract_diagnostic_from_path)
    df_filtered = df[df['diagnostic'] != 'unknown'].copy()
    
    print(f"   📊 Total cells: {len(df_filtered):,}")
    print(f"   📊 Available clusters: {df_filtered['cluster'].nunique()}")
    
    # Auto-detect cluster samples directory
    if cluster_samples_dir is None:
        possible_dirs = [
            Path.cwd() / 'output' / 'cluster_samples',
            Path.cwd() / 'cluster_samples',
            Path.cwd() / 'cluster_tile_samples', 
            Path.cwd() / 'Downloads' / 'cluster_samples',
            Path.cwd().parent / 'cluster_samples'
        ]
        
        for dir_path in possible_dirs:
            if dir_path.exists():
                cluster_samples_dir = dir_path
                break
    
    if cluster_samples_dir is None or not Path(cluster_samples_dir).exists():
        print(f"   ⚠️  Cluster samples directory not found. Cannot create visualizations.")
        return
    
    cluster_samples_path = Path(cluster_samples_dir)
    print(f"   📁 Using cluster samples from: {cluster_samples_path}")
    
    # Create output directory
    output_path = Path(output_dir)
    all_clusters_dir = output_path / 'all_clusters_visualizations'
    all_clusters_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all unique clusters
    all_clusters = sorted(df_filtered['cluster'].unique())
    print(f"   🎯 Processing {len(all_clusters)} clusters: {all_clusters}")
    
    # Create contingency table once
    contingency_table = pd.crosstab(df_filtered['diagnostic'], df_filtered['cluster'])
    
    successful_viz = 0
    failed_viz = 0
    
    # Process each cluster
    for cluster_id in all_clusters:
        print(f"\n   🔄 Processing Cluster {cluster_id}...")
        
        # Check if cluster samples exist
        cluster_dir = cluster_samples_path / f"cluster_{cluster_id:02d}"
        
        if not cluster_dir.exists():
            print(f"      ⚠️  No samples found for cluster {cluster_id}")
            failed_viz += 1
            continue
        
        # Get sample images
        image_files = list(cluster_dir.glob("*.jpg")) + list(cluster_dir.glob("*.png"))
        
        if len(image_files) == 0:
            print(f"      ⚠️  No images found for cluster {cluster_id}")
            failed_viz += 1
            continue
        
        # Calculate statistics for this cluster
        try:
            cluster_counts = contingency_table[cluster_id]
            other_counts = contingency_table.drop(columns=[cluster_id]).sum(axis=1)
            
            # 2x2 contingency table
            table_2x2 = pd.DataFrame({
                'cluster': cluster_counts,
                'other': other_counts
            })
            
            from scipy.stats import chi2_contingency
            chi2, p_value, dof, expected = chi2_contingency(table_2x2)
            
            # Effect size (Cramer's V)
            n = table_2x2.sum().sum()
            cramers_v = np.sqrt(chi2 / (n * (min(table_2x2.shape) - 1)))
            
            # Odds ratio for cancer vs no_cancer
            if 'cancer' in table_2x2.index and 'no_cancer' in table_2x2.index:
                a = table_2x2.loc['cancer', 'cluster']
                b = table_2x2.loc['cancer', 'other']
                c = table_2x2.loc['no_cancer', 'cluster']
                d = table_2x2.loc['no_cancer', 'other']
                
                if b > 0 and d > 0:
                    odds_ratio = (a * d) / (b * c) if c > 0 else float('inf')
                else:
                    odds_ratio = float('inf')
            else:
                odds_ratio = None
            
            # Calculate proportions
            cancer_prop = table_2x2.loc['cancer', 'cluster'] / table_2x2.loc['cancer'].sum() if 'cancer' in table_2x2.index else 0
            no_cancer_prop = table_2x2.loc['no_cancer', 'cluster'] / table_2x2.loc['no_cancer'].sum() if 'no_cancer' in table_2x2.index else 0
            
            # Create cluster row data
            cluster_data = {
                'cluster': cluster_id,
                'chi2_statistic': chi2,
                'p_value': p_value,
                'cramers_v': cramers_v,
                'odds_ratio': odds_ratio,
                'cancer_proportion': cancer_prop,
                'no_cancer_proportion': no_cancer_prop,
                'enriched_in': 'cancer' if cancer_prop > no_cancer_prop else 'no_cancer',
                'significant': p_value < 0.05,
                'p_value_bonferroni': p_value * len(all_clusters),  # Bonferroni correction
                'significant_bonferroni': (p_value * len(all_clusters)) < 0.05
            }
            
            # Create visualization
            diagnosis = cluster_data['enriched_in']
            _create_single_cluster_visualization(
                pd.Series(cluster_data), image_files, all_clusters_dir, diagnosis
            )
            
            successful_viz += 1
            
            # Show stats for significant clusters
            if cluster_data['significant']:
                sig_symbol = "✅" if cluster_data['significant'] else "❌"
                print(f"      {sig_symbol} p={p_value:.2e}, OR={odds_ratio:.2f}, enriched in {diagnosis}")
            else:
                print(f"      ❌ Not significant (p={p_value:.2e})")
                
        except Exception as e:
            print(f"      ❌ Error processing cluster {cluster_id}: {e}")
            failed_viz += 1
            continue
    
    # Summary
    print(f"\n   📊 SUMMARY:")
    print(f"      ✅ Successful visualizations: {successful_viz}")
    print(f"      ❌ Failed visualizations: {failed_viz}")
    print(f"      📁 Output directory: {all_clusters_dir}")
    
    # Create index file
    _create_cluster_index_html(all_clusters_dir, all_clusters, successful_viz)
    
    print(f"   ✅ All cluster visualizations completed!")

def _create_cluster_index_html(output_dir, all_clusters, successful_count):
    """Create an HTML index file to browse all cluster visualizations"""
    
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>All Clusters Visualizations</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            .cluster-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; }}
            .cluster-card {{ border: 1px solid #ddd; padding: 10px; border-radius: 8px; }}
            .cluster-card img {{ max-width: 100%; height: auto; }}
            .cancer {{ border-color: #ff6b6b; }}
            .no_cancer {{ border-color: #4ecdc4; }}
            h1 {{ text-align: center; color: #333; }}
            .summary {{ text-align: center; margin-bottom: 30px; color: #666; }}
        </style>
    </head>
    <body>
        <h1>🔬 All Clusters Visualizations</h1>
        <div class="summary">
            <p>Total clusters processed: {successful_count} | Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
        
        <div class="cluster-grid">
    """
    
    # Add each cluster
    for cluster_id in all_clusters:
        # Find the image files for this cluster
        cancer_file = output_dir / f"cluster_{cluster_id:02d}_cancer_samples.png"
        no_cancer_file = output_dir / f"cluster_{cluster_id:02d}_no_cancer_samples.png"
        
        if cancer_file.exists():
            diagnosis = "cancer"
            image_file = cancer_file.name
            card_class = "cancer"
        elif no_cancer_file.exists():
            diagnosis = "no_cancer"
            image_file = no_cancer_file.name
            card_class = "no_cancer"
        else:
            continue
        
        html_content += f"""
            <div class="cluster-card {card_class}">
                <h3>Cluster {cluster_id:02d} - {diagnosis.replace('_', ' ').title()}</h3>
                <img src="{image_file}" alt="Cluster {cluster_id} samples">
            </div>
        """
    
    html_content += """
        </div>
    </body>
    </html>
    """
    
    # Save HTML file
    with open(output_dir / 'index.html', 'w') as f:
        f.write(html_content)
    
    print(f"      📄 Created index.html for easy browsing")

def save_comprehensive_results(df, contingency_table, proportions, results_df, chi2_overall, p_overall, output_dir):
    """Save all analysis results"""
    print("\n💾 Saving comprehensive results...")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save main results
    results_df.to_csv(output_path / 'cluster_diagnostic_associations.csv', index=False)
    
    # Save contingency table
    contingency_table.to_csv(output_path / 'contingency_table.csv')
    
    # Save proportions
    proportions.to_csv(output_path / 'cluster_proportions.csv')
    
    # Save individual cell data with diagnostics
    df.to_csv(output_path / 'clustering_results_with_diagnostics.csv', index=False)
    
    # Create summary report
    summary = {
        'analysis_date': pd.Timestamp.now().isoformat(),
        'total_cells_analyzed': len(df),
        'total_clusters': df['cluster'].nunique(),
        'diagnostic_distribution': df['diagnostic'].value_counts().to_dict(),
        'overall_chi_square': {
            'chi2_statistic': float(chi2_overall),
            'p_value': float(p_overall),
            'significant': float(p_overall) < 0.05
        },
        'significant_clusters_p05': int(results_df['significant'].sum()),
        'significant_clusters_bonferroni': int(results_df['significant_bonferroni'].sum()),
        'top_cancer_enriched': results_df[
            (results_df['enriched_in'] == 'cancer') & results_df['significant']
        ]['cluster'].tolist()[:5],
        'top_no_cancer_enriched': results_df[
            (results_df['enriched_in'] == 'no_cancer') & results_df['significant']
        ]['cluster'].tolist()[:5],
        'files_generated': [
            'cluster_diagnostic_associations.csv',
            'contingency_table.csv',
            'cluster_proportions.csv',
            'clustering_results_with_diagnostics.csv',
            'cluster_proportions_heatmap.png',
            'volcano_plot.png',
            'comprehensive_analysis.png',
            'diagnostic_distribution.png'
        ]
    }
    
    with open(output_path / 'analysis_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"   ✅ Results saved to {output_path}")
    print(f"   📊 {summary['significant_clusters_p05']} significant cluster associations (p < 0.05)")
    print(f"   📊 {summary['significant_clusters_bonferroni']} significant after Bonferroni correction")

def main():
    parser = argparse.ArgumentParser(description="Cluster Diagnostic Analysis")
    parser.add_argument('--clustering-results', required=True, help='Path to clustering results CSV')
    parser.add_argument('--output-dir', default='diagnostic_analysis_results', help='Output directory')
    parser.add_argument('--alpha', type=float, default=0.05, help='Significance level (default: 0.05)')
    parser.add_argument('--cluster-samples-dir', help='Path to cluster samples directory (auto-detected if not specified)')
    parser.add_argument('--single-cluster', type=int, help='Create visualization for a single specific cluster only')
    parser.add_argument('--all-clusters', action='store_true', help='Create visualizations for ALL clusters (not just significant ones)')
    
    args = parser.parse_args()
    
    # Check if single cluster mode
    if args.single_cluster is not None:
        print("="*70)
        print(f"🎯 SINGLE CLUSTER VISUALIZATION - Cluster {args.single_cluster}")
        print("="*70)
        print(f"Clustering results: {args.clustering_results}")
        print(f"Output directory: {args.output_dir}")
        print("="*70)
        
        # Create visualization for single cluster only
        create_single_cluster_viz_only(
            args.clustering_results, 
            args.single_cluster, 
            args.output_dir,
            args.cluster_samples_dir
        )
        
        print("\n" + "="*70)
        print("✅ SINGLE CLUSTER VISUALIZATION COMPLETED!")
        print("="*70)
        return
    
    # Check if all clusters mode
    if args.all_clusters:
        print("="*70)
        print("🖼️  ALL CLUSTERS VISUALIZATION MODE")
        print("="*70)
        print(f"Clustering results: {args.clustering_results}")
        print(f"Output directory: {args.output_dir}")
        print("="*70)
        
        # Create visualizations for all clusters
        create_all_clusters_visualizations(
            args.clustering_results,
            args.output_dir,
            args.cluster_samples_dir
        )
        
        print("\n" + "="*70)
        print("✅ ALL CLUSTERS VISUALIZATIONS COMPLETED!")
        print("="*70)
        print(f"📁 Check: {args.output_dir}/all_clusters_visualizations/")
        print(f"🌐 Open: {args.output_dir}/all_clusters_visualizations/index.html")
        print("="*70)
        return
    
    # Full analysis mode
    print("="*70)
    print("🔬 CLUSTER DIAGNOSTIC ANALYSIS")
    print("="*70)
    print(f"Clustering results: {args.clustering_results}")
    print(f"Output directory: {args.output_dir}")
    print(f"Significance level: {args.alpha}")
    print("="*70)
    
    # Load and prepare data
    df = load_and_prepare_data(args.clustering_results)
    
    # Calculate cluster proportions
    contingency_table, proportions = calculate_cluster_proportions(df)
    
    # Perform chi-square analysis
    results_df, chi2_overall, p_overall = perform_chi_square_analysis(contingency_table, args.alpha)
    
    # Create visualizations
    create_comprehensive_visualizations(df, contingency_table, proportions, results_df, args.output_dir)
    
    # Create cluster sample visualizations
    create_cluster_sample_visualizations(results_df, args.output_dir, args.cluster_samples_dir)
    
    # Save results
    save_comprehensive_results(df, contingency_table, proportions, results_df, chi2_overall, p_overall, args.output_dir)
    
    print("\n" + "="*70)
    print("✅ DIAGNOSTIC ANALYSIS COMPLETED!")
    print("="*70)
    print(f"📁 Results saved to: {args.output_dir}")
    print(f"📊 Key findings:")
    
    if len(results_df) > 0:
        cancer_enriched = results_df[
            (results_df['enriched_in'] == 'cancer') & results_df['significant']
        ]['cluster'].tolist()
        
        no_cancer_enriched = results_df[
            (results_df['enriched_in'] == 'no_cancer') & results_df['significant']
        ]['cluster'].tolist()
        
        print(f"   🔴 Cancer-enriched clusters: {cancer_enriched}")
        print(f"   🔵 No-cancer-enriched clusters: {no_cancer_enriched}")
        
        if len(cancer_enriched) > 0 or len(no_cancer_enriched) > 0:
            print(f"   ⚡ These clusters show significant diagnostic associations!")
        else:
            print(f"   ⚠️  No significant cluster-diagnostic associations found")
    
    print("="*70)

if __name__ == "__main__":
    main() 