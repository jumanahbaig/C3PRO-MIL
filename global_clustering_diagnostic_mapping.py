#!/usr/bin/env python3
"""
Global Clustering Diagnostic Mapping
Refait le même mapping que le clustering global avec coloration diagnostique (rouge=cancer, bleu=non-cancer)
et analyse des associations cluster-diagnostic significatives

Features:
- Projection UMAP similaire au clustering global
- Coloration rouge (cancer) / bleu (non-cancer) des tiles
- Analyse statistique des associations cluster-diagnostic
- Identification des clusters significativement associés
- Visualisations interactives et statiques

Usage:
    python global_clustering_diagnostic_mapping.py \
        --clustering-results path/to/final_clusters.csv \
        --centroids-file path/to/cluster_centroids_detailed.json \
        --output-dir diagnostic_mapping_results

Copyright (c) 2024 Maxence PELLOUX
"""

import numpy as np
import pandas as pd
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

# UMAP and visualization imports
try:
    from umap import UMAP
    UMAP_AVAILABLE = True
    print("✅ UMAP available")
except ImportError:
    UMAP_AVAILABLE = False
    print("❌ UMAP not available - install with: pip install umap-learn")
    exit(1)

try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
    print("✅ Plotly available")
except ImportError:
    PLOTLY_AVAILABLE = False
    print("⚠️  Plotly not available - install with: pip install plotly")

def extract_diagnostic_from_data(df):
    """Extract diagnostic category from available data columns"""
    print("🔍 Extracting diagnostic information...")
    
    # Check if diagnostic columns already exist
    if 'diagnostic_category' in df.columns:
        print("   ✅ Found 'diagnostic_category' column")
        return df['diagnostic_category']
    elif 'diagnostic' in df.columns:
        print("   ✅ Found 'diagnostic' column, extracting category")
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
        return df['diagnostic'].apply(extract_category)
    elif 'tile_filename' in df.columns:
        print("   ✅ Found 'tile_filename' column, extracting from filenames")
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
        return df['tile_filename'].apply(extract_from_filename)
    else:
        print("   ❌ No diagnostic information found in data")
        print(f"   Available columns: {list(df.columns)}")
        return pd.Series(['unknown'] * len(df), index=df.index)

def load_clustering_results(clustering_file):
    """Load and prepare global clustering results"""
    print(f"📂 Loading clustering results from {clustering_file}")
    start_time = time.time()
    
    df = pd.read_csv(clustering_file)
    load_time = time.time() - start_time
    
    print(f"   ✅ Loaded in {load_time:.1f}s")
    print(f"   📊 Total tiles: {len(df):,}")
    print(f"   📊 Columns: {list(df.columns)}")
    
    # Check required columns
    if 'global_cluster_id' not in df.columns:
        print("   ❌ Missing 'global_cluster_id' column")
        exit(1)
    
    # Extract diagnostic information
    df['diagnostic_category'] = extract_diagnostic_from_data(df)
    
    # Remove unknown diagnostics
    original_count = len(df)
    df = df[df['diagnostic_category'] != 'unknown']
    print(f"   📊 After removing unknown diagnostics: {len(df):,} tiles ({len(df)/original_count:.1%} retained)")
    
    # Display diagnostic distribution
    diagnostic_counts = df['diagnostic_category'].value_counts()
    print(f"\n   📊 Diagnostic distribution:")
    for diagnostic, count in diagnostic_counts.items():
        percentage = (count / len(df)) * 100
        print(f"      {diagnostic}: {count:,} tiles ({percentage:.1f}%)")
    
    # Display cluster distribution
    cluster_counts = df['global_cluster_id'].nunique()
    print(f"   📊 Global clusters: {cluster_counts}")
    
    return df

def load_cluster_centroids(centroids_file):
    """Load cluster centroids from JSON file"""
    print(f"📂 Loading cluster centroids from {centroids_file}")
    
    if not Path(centroids_file).exists():
        print(f"   ❌ Centroids file not found: {centroids_file}")
        return None
    
    with open(centroids_file, 'r') as f:
        centroids_dict = json.load(f)
    
    # Convert to DataFrame
    centroids_data = []
    for cluster_id, centroid in centroids_dict.items():
        centroids_data.append({
            'global_cluster_id': int(cluster_id),
            'centroid': centroid
        })
    
    centroids_df = pd.DataFrame(centroids_data)
    print(f"   ✅ Loaded centroids for {len(centroids_df)} clusters")
    print(f"   📊 Feature dimensions: {len(centroids_data[0]['centroid'])}")
    
    return centroids_df

def calculate_cluster_statistics(df):
    """Calculate detailed statistics for each cluster"""
    print(f"\n📊 Calculating cluster statistics...")
    
    stats_records = []
    
    for cluster_id in sorted(df['global_cluster_id'].unique()):
        cluster_data = df[df['global_cluster_id'] == cluster_id]
        total_cells = len(cluster_data)
        
        # Diagnostic distribution
        diagnostic_counts = cluster_data['diagnostic_category'].value_counts()
        cancer_count = diagnostic_counts.get('cancer', 0)
        no_cancer_count = diagnostic_counts.get('no_cancer', 0)
        
        # Proportions
        cancer_prop = cancer_count / total_cells if total_cells > 0 else 0
        no_cancer_prop = no_cancer_count / total_cells if total_cells > 0 else 0
        
        # Enrichment classification
        if cancer_prop >= 0.8:
            enrichment_category = 'cancer_exclusive'
        elif cancer_prop >= 0.6:
            enrichment_category = 'cancer_enriched'
        elif no_cancer_prop >= 0.8:
            enrichment_category = 'no_cancer_exclusive'
        elif no_cancer_prop >= 0.6:
            enrichment_category = 'no_cancer_enriched'
        else:
            enrichment_category = 'mixed'
        
        stats_record = {
            'global_cluster_id': cluster_id,
            'total_cells': total_cells,
            'cancer_count': cancer_count,
            'no_cancer_count': no_cancer_count,
            'cancer_proportion': cancer_prop,
            'no_cancer_proportion': no_cancer_prop,
            'enrichment_category': enrichment_category
        }
        
        stats_records.append(stats_record)
    
    stats_df = pd.DataFrame(stats_records)
    
    print(f"   ✅ Statistics calculated for {len(stats_df)} clusters")
    
    # Display enrichment distribution
    enrichment_counts = stats_df['enrichment_category'].value_counts()
    print(f"\n   📊 Cluster enrichment categories:")
    for category, count in enrichment_counts.items():
        print(f"      {category}: {count} clusters")
    
    return stats_df

def perform_statistical_tests(df, alpha=0.05):
    """Perform statistical tests for cluster-diagnostic associations"""
    print(f"\n🧪 Performing statistical tests (α = {alpha})...")
    
    # Overall chi-square test
    contingency_table = pd.crosstab(df['global_cluster_id'], df['diagnostic_category'])
    chi2_overall, p_overall, dof, expected = chi2_contingency(contingency_table)
    
    print(f"   📊 Overall Chi-square test:")
    print(f"      Chi2 = {chi2_overall:.3f}, p = {p_overall:.2e}")
    print(f"      {'Significant' if p_overall < alpha else 'Not significant'} association")
    
    # Individual cluster tests
    test_results = []
    unique_clusters = sorted(df['global_cluster_id'].unique())
    
    print(f"   🔬 Testing {len(unique_clusters)} individual clusters...")
    
    for cluster_id in unique_clusters:
        cluster_mask = df['global_cluster_id'] == cluster_id
        
        # Create 2x2 contingency table for this cluster
        cluster_cancer = sum((cluster_mask) & (df['diagnostic_category'] == 'cancer'))
        cluster_no_cancer = sum((cluster_mask) & (df['diagnostic_category'] == 'no_cancer'))
        other_cancer = sum((~cluster_mask) & (df['diagnostic_category'] == 'cancer'))
        other_no_cancer = sum((~cluster_mask) & (df['diagnostic_category'] == 'no_cancer'))
        
        # Fisher's exact test
        if cluster_cancer + cluster_no_cancer > 0 and other_cancer + other_no_cancer > 0:
            try:
                odds_ratio, p_fisher = fisher_exact([[cluster_cancer, cluster_no_cancer],
                                                   [other_cancer, other_no_cancer]])
                
                # Determine enrichment direction
                cluster_cancer_prop = cluster_cancer / (cluster_cancer + cluster_no_cancer)
                overall_cancer_prop = (cluster_cancer + other_cancer) / len(df)
                
                if cluster_cancer_prop > overall_cancer_prop:
                    enriched_in = 'cancer'
                else:
                    enriched_in = 'no_cancer'
                
                test_result = {
                    'global_cluster_id': cluster_id,
                    'cluster_cancer': cluster_cancer,
                    'cluster_no_cancer': cluster_no_cancer,
                    'cluster_total': cluster_cancer + cluster_no_cancer,
                    'cluster_cancer_prop': cluster_cancer_prop,
                    'odds_ratio': odds_ratio,
                    'p_fisher': p_fisher,
                    'enriched_in': enriched_in,
                    'significant_fisher': p_fisher < alpha
                }
                
                test_results.append(test_result)
                
            except Exception as e:
                print(f"      ⚠️  Failed to test cluster {cluster_id}: {e}")
    
    if test_results:
        test_df = pd.DataFrame(test_results)
        
        # Bonferroni correction
        n_tests = len(test_df)
        bonferroni_alpha = alpha / n_tests
        test_df['significant_fisher_bonferroni'] = test_df['p_fisher'] < bonferroni_alpha
        
        # Summary
        n_significant = test_df['significant_fisher'].sum()
        n_significant_bonferroni = test_df['significant_fisher_bonferroni'].sum()
        
        print(f"   📊 Test results:")
        print(f"      Significant clusters (p < {alpha}): {n_significant}/{len(test_df)}")
        print(f"      Significant after Bonferroni: {n_significant_bonferroni}/{len(test_df)}")
        
        # Top significant clusters
        if n_significant > 0:
            top_significant = test_df[test_df['significant_fisher']].nsmallest(10, 'p_fisher')
            print(f"\n   🎯 Top significant clusters:")
            for _, row in top_significant.iterrows():
                cluster_id = row['global_cluster_id']
                p_val = row['p_fisher']
                enrichment = row['enriched_in']
                cancer_prop = row['cluster_cancer_prop']
                print(f"      Cluster {cluster_id:2d}: p={p_val:.2e}, {enrichment} enriched ({cancer_prop:.1%} cancer)")
        
        return test_df, chi2_overall, p_overall
    else:
        print("   ❌ No valid statistical tests performed")
        return None, chi2_overall, p_overall

def perform_umap_projection(centroids_df, stats_df, n_neighbors=15, min_dist=0.1):
    """Perform UMAP projection on cluster centroids"""
    print(f"\n🗺️  Performing UMAP projection on cluster centroids...")
    print(f"   Parameters: n_neighbors={n_neighbors}, min_dist={min_dist}")
    
    # Extract centroid features
    centroid_features = np.array([centroid for centroid in centroids_df['centroid']])
    
    print(f"   📊 Centroid features shape: {centroid_features.shape}")
    
    # Perform UMAP
    start_time = time.time()
    umap_reducer = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=42,
        verbose=True
    )
    
    umap_embedding = umap_reducer.fit_transform(centroid_features)
    umap_time = time.time() - start_time
    
    print(f"   ✅ UMAP completed in {umap_time:.1f}s")
    
    # Create results DataFrame
    umap_results = centroids_df[['global_cluster_id']].copy()
    umap_results['umap_x'] = umap_embedding[:, 0]
    umap_results['umap_y'] = umap_embedding[:, 1]
    
    # Merge with statistics
    umap_results = umap_results.merge(stats_df, on='global_cluster_id', how='left')
    
    print(f"   📊 UMAP results: {len(umap_results)} clusters projected")
    
    return umap_results, umap_reducer

def create_diagnostic_visualizations(df, umap_results, stats_df, test_results, output_dir):
    """Create comprehensive diagnostic visualizations"""
    print(f"\n🎨 Creating diagnostic visualizations...")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # 1. Main UMAP plot with diagnostic coloring (comme demandé)
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    
    # Plot 1: UMAP avec coloration diagnostique (rouge=cancer, bleu=non-cancer)
    ax1 = axes[0, 0]
    
    # Définir les couleurs exactes demandées
    diagnostic_colors = {
        'cancer': '#d62728',        # Rouge
        'no_cancer': '#1f77b4',     # Bleu
        'mixed': '#2ca02c'          # Vert pour les clusters mixtes
    }
    
    for category in ['cancer', 'no_cancer', 'mixed']:
        mask = umap_results['enrichment_category'].str.contains(category)
        if mask.any():
            category_data = umap_results[mask]
            sizes = category_data['total_cells'] / 10  # Taille proportionnelle
            
            ax1.scatter(category_data['umap_x'], category_data['umap_y'],
                       c=diagnostic_colors.get(category, '#808080'),
                       s=sizes, alpha=0.7, 
                       label=f'{category.replace("_", " ").title()} clusters')
    
    # Annoter les clusters significatifs
    if test_results is not None:
        significant_clusters = test_results[test_results['significant_fisher']]
        for _, cluster in significant_clusters.iterrows():
            cluster_id = cluster['global_cluster_id']
            cluster_umap = umap_results[umap_results['global_cluster_id'] == cluster_id]
            if not cluster_umap.empty:
                ax1.annotate(f'C{cluster_id}', 
                           (cluster_umap['umap_x'].iloc[0], cluster_umap['umap_y'].iloc[0]),
                           xytext=(5, 5), textcoords='offset points',
                           fontsize=8, fontweight='bold')
    
    ax1.set_title('Global Clusters UMAP Projection\nColored by Diagnostic Enrichment', fontsize=14, fontweight='bold')
    ax1.set_xlabel('UMAP 1')
    ax1.set_ylabel('UMAP 2')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Distribution des proportions cancer
    ax2 = axes[0, 1]
    cancer_props = umap_results['cancer_proportion']
    ax2.hist(cancer_props, bins=20, alpha=0.7, color='steelblue', edgecolor='black')
    ax2.axvline(cancer_props.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {cancer_props.mean():.2f}')
    ax2.set_title('Distribution of Cancer Proportions Across Clusters')
    ax2.set_xlabel('Cancer Proportion')
    ax2.set_ylabel('Number of Clusters')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Cluster sizes vs cancer proportion
    ax3 = axes[1, 0]
    scatter = ax3.scatter(umap_results['total_cells'], umap_results['cancer_proportion'],
                         c=umap_results['cancer_proportion'], cmap='RdBu_r',
                         s=60, alpha=0.7, edgecolors='black', linewidth=0.5)
    ax3.set_title('Cluster Size vs Cancer Proportion')
    ax3.set_xlabel('Total Cells in Cluster')
    ax3.set_ylabel('Cancer Proportion')
    ax3.set_xscale('log')
    plt.colorbar(scatter, ax=ax3, label='Cancer Proportion')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Significance volcano plot
    ax4 = axes[1, 1]
    if test_results is not None and len(test_results) > 0:
        # Préparer les données pour le volcano plot
        log_p = -np.log10(test_results['p_fisher'].clip(lower=1e-20))
        log_odds = np.log2(test_results['odds_ratio'].clip(lower=1e-10))
        
        # Colorer selon l'enrichissement et la significativité
        colors = []
        for _, row in test_results.iterrows():
            if row['significant_fisher']:
                if row['enriched_in'] == 'cancer':
                    colors.append('#d62728')  # Rouge pour cancer significatif
                else:
                    colors.append('#1f77b4')  # Bleu pour no_cancer significatif
            else:
                colors.append('#808080')  # Gris pour non significatif
        
        scatter = ax4.scatter(log_odds, log_p, c=colors, s=60, alpha=0.7, edgecolors='black', linewidth=0.5)
        
        # Lignes de significativité
        ax4.axhline(-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p = 0.05')
        ax4.axvline(0, color='black', linestyle='-', alpha=0.5)
        
        # Annoter les clusters les plus significatifs
        top_significant = test_results.nsmallest(5, 'p_fisher')
        for _, row in top_significant.iterrows():
            cluster_id = row['global_cluster_id']
            x = np.log2(row['odds_ratio'])
            y = -np.log10(row['p_fisher'])
            ax4.annotate(f'C{cluster_id}', (x, y), xytext=(5, 5), 
                        textcoords='offset points', fontsize=8, fontweight='bold')
        
        ax4.set_title('Volcano Plot: Cluster-Diagnostic Associations')
        ax4.set_xlabel('Log2(Odds Ratio)')
        ax4.set_ylabel('-Log10(p-value)')
        ax4.legend()
    else:
        ax4.text(0.5, 0.5, 'No statistical test results available', 
                ha='center', va='center', transform=ax4.transAxes, fontsize=12)
        ax4.set_title('Statistical Test Results')
    
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path / 'diagnostic_mapping_comprehensive.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. UMAP simple avec coloration rouge/bleu comme demandé
    plt.figure(figsize=(12, 10))
    
    # Plot de base
    for category, color in [('cancer', '#d62728'), ('no_cancer', '#1f77b4')]:
        mask = umap_results['enrichment_category'].str.contains(category)
        if mask.any():
            category_data = umap_results[mask]
            sizes = category_data['total_cells'] / 5  # Taille proportionnelle
            
            plt.scatter(category_data['umap_x'], category_data['umap_y'],
                       c=color, s=sizes, alpha=0.7, 
                       label=f'{category.replace("_", " ").title()} enriched',
                       edgecolors='black', linewidth=0.5)
    
    # Mixed clusters en gris
    mixed_mask = umap_results['enrichment_category'] == 'mixed'
    if mixed_mask.any():
        mixed_data = umap_results[mixed_mask]
        sizes = mixed_data['total_cells'] / 5
        plt.scatter(mixed_data['umap_x'], mixed_data['umap_y'],
                   c='#808080', s=sizes, alpha=0.7,
                   label='Mixed clusters', edgecolors='black', linewidth=0.5)
    
    # Annoter TOUS les clusters
    for _, cluster in umap_results.iterrows():
        cluster_id = cluster['global_cluster_id']
        plt.annotate(f'{cluster_id}', 
                   (cluster['umap_x'], cluster['umap_y']),
                   xytext=(0, 0), textcoords='offset points',
                   fontsize=8, fontweight='bold', ha='center', va='center',
                   bbox=dict(boxstyle='circle,pad=0.2', facecolor='white', alpha=0.7))
    
    plt.title('Global Clusters: Diagnostic Mapping\n(Rouge = Cancer enriched, Bleu = No Cancer enriched)', 
              fontsize=16, fontweight='bold')
    plt.xlabel('UMAP 1', fontsize=12)
    plt.ylabel('UMAP 2', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path / 'diagnostic_mapping_simple.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Visualizations saved to {output_path}")

def create_interactive_plotly_visualization(umap_results, df, test_results, output_dir):
    """Create interactive Plotly visualization"""
    if not PLOTLY_AVAILABLE:
        print("   ⚠️  Plotly not available - skipping interactive visualization")
        return
    
    print(f"\n🌐 Creating interactive Plotly visualization...")
    
    output_path = Path(output_dir)
    
    # Prepare data
    plot_data = umap_results.copy()
    if test_results is not None:
        plot_data = plot_data.merge(test_results[['global_cluster_id', 'p_fisher', 'odds_ratio', 'significant_fisher']], 
                                   on='global_cluster_id', how='left')
    
    # Create interactive plot
    fig = go.Figure()
    
    # Color mapping
    enrichment_colors = {
        'cancer_exclusive': '#8B0000',    # Rouge foncé
        'cancer_enriched': '#d62728',     # Rouge
        'mixed': '#2ca02c',               # Vert
        'no_cancer_enriched': '#1f77b4',  # Bleu
        'no_cancer_exclusive': '#000080'  # Bleu foncé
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
                if 'p_fisher' in row and not pd.isna(row['p_fisher']):
                    text += f"p-value: {row['p_fisher']:.2e}<br>"
                    text += f"Odds Ratio: {row['odds_ratio']:.2f}<br>"
                    text += f"Significant: {'Yes' if row['significant_fisher'] else 'No'}"
                hover_text.append(text)
            
            fig.add_trace(go.Scatter(
                x=category_data['umap_x'],
                y=category_data['umap_y'],
                mode='markers',
                marker=dict(
                    size=category_data['total_cells'] / 20,
                    color=enrichment_colors.get(category, '#808080'),
                    line=dict(width=1, color='black'),
                    sizemode='diameter',
                    sizemin=5
                ),
                text=[f"C{cid}" for cid in category_data['global_cluster_id']],
                textposition="middle center",
                textfont=dict(size=10, color='white'),
                hovertext=hover_text,
                hoverinfo='text',
                name=category.replace('_', ' ').title()
            ))
    
    fig.update_layout(
        title="Interactive Global Clusters Diagnostic Mapping",
        xaxis_title="UMAP 1",
        yaxis_title="UMAP 2",
        width=1000,
        height=800,
        showlegend=True,
        hovermode='closest'
    )
    
    # Save interactive plot
    fig.write_html(output_path / 'interactive_diagnostic_mapping.html')
    print(f"   ✅ Interactive visualization saved to {output_path / 'interactive_diagnostic_mapping.html'}")

def save_comprehensive_results(df, stats_df, test_results, umap_results, output_dir):
    """Save all analysis results"""
    print(f"\n💾 Saving comprehensive results...")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Main results
    if test_results is not None:
        test_results.to_csv(output_path / 'cluster_diagnostic_associations.csv', index=False)
    
    stats_df.to_csv(output_path / 'cluster_statistics.csv', index=False)
    
    if umap_results is not None:
        umap_results.to_csv(output_path / 'cluster_umap_projections.csv', index=False)
    
    # Summary report
    summary = {
        'analysis_date': pd.Timestamp.now().isoformat(),
        'total_tiles_analyzed': len(df),
        'total_clusters': df['global_cluster_id'].nunique(),
        'diagnostic_distribution': df['diagnostic_category'].value_counts().to_dict(),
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
    parser = argparse.ArgumentParser(description="Global Clustering Diagnostic Mapping")
    parser.add_argument('--clustering-results', required=True, help='Path to final_clusters.csv from global clustering')
    parser.add_argument('--centroids-file', help='Path to cluster centroids JSON (auto-detected if not specified)')
    parser.add_argument('--output-dir', default='diagnostic_mapping_results', help='Output directory')
    parser.add_argument('--alpha', type=float, default=0.05, help='Significance level (default: 0.05)')
    parser.add_argument('--umap-neighbors', type=int, default=15, help='UMAP n_neighbors parameter')
    parser.add_argument('--umap-min-dist', type=float, default=0.1, help='UMAP min_dist parameter')
    
    args = parser.parse_args()
    
    print("="*80)
    print("🔬 GLOBAL CLUSTERING DIAGNOSTIC MAPPING")
    print("="*80)
    print(f"Clustering results: {args.clustering_results}")
    print(f"Output directory: {args.output_dir}")
    print(f"Significance level: {args.alpha}")
    print("="*80)
    
    start_time = time.time()
    
    # Step 1: Load clustering results
    df = load_clustering_results(args.clustering_results)
    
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
        print(f"   Available files in {Path(args.clustering_results).parent}:")
        for f in Path(args.clustering_results).parent.iterdir():
            if 'centroid' in f.name.lower():
                print(f"      {f.name}")
    
    # Step 5: Create visualizations
    if umap_results is not None:
        create_diagnostic_visualizations(df, umap_results, stats_df, test_results, args.output_dir)
        create_interactive_plotly_visualization(umap_results, df, test_results, args.output_dir)
    
    # Step 6: Save results
    save_comprehensive_results(df, stats_df, test_results, umap_results, args.output_dir)
    
    total_time = time.time() - start_time
    
    print("\n" + "="*80)
    print("✅ DIAGNOSTIC MAPPING ANALYSIS COMPLETED!")
    print("="*80)
    print(f"⏱️  Total time: {total_time/60:.1f} minutes")
    print(f"📁 Results saved to: {args.output_dir}")
    
    # Display key findings
    if test_results is not None and len(test_results) > 0:
        n_significant = test_results['significant_fisher'].sum()
        n_cancer_enriched = test_results[
            (test_results['enriched_in'] == 'cancer') & test_results['significant_fisher']
        ].shape[0]
        n_no_cancer_enriched = test_results[
            (test_results['enriched_in'] == 'no_cancer') & test_results['significant_fisher']
        ].shape[0]
        
        print(f"\n🎯 KEY FINDINGS:")
        print(f"   📊 Total clusters analyzed: {len(stats_df)}")
        print(f"   📊 Significantly associated clusters: {n_significant}")
        print(f"   🔴 Cancer-enriched significant: {n_cancer_enriched}")
        print(f"   🔵 No-cancer-enriched significant: {n_no_cancer_enriched}")
        
        if n_significant > 0:
            print(f"\n   🎯 Most significant clusters:")
            top_significant = test_results[test_results['significant_fisher']].nsmallest(5, 'p_fisher')
            for _, row in top_significant.iterrows():
                cluster_id = row['global_cluster_id']
                p_val = row['p_fisher']
                enrichment = row['enriched_in']
                cancer_prop = row['cluster_cancer_prop']
                color = "🔴" if enrichment == 'cancer' else "🔵"
                print(f"      {color} Cluster {cluster_id:2d}: p={p_val:.2e}, {cancer_prop:.1%} cancer")
    
    print("="*80)

if __name__ == "__main__":
    main() 