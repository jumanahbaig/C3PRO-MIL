#!/usr/bin/env python3
"""
Simplified Survival and Clustering Analysis Script
Focus on Good vs Bad Survival Analysis (excluding non-cancers)

Usage:
    python survival_clustering_analysis_simplified.py

Features:
    - Automatically detects clustering results and survival data
    - Excludes non-cancer cases
    - Splits into good vs bad survival based on follow-up time
    - Analyzes cluster associations with survival outcomes
    - Creates focused visualizations and statistical reports
"""

import sys
import subprocess
import os
from pathlib import Path

def install_package(package):
    """Install a package using pip"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        return True
    except subprocess.CalledProcessError:
        return False

def check_and_install_dependencies():
    """Check and install required dependencies"""
    required_packages = [
        "pandas>=1.5.0",
        "numpy>=1.20.0", 
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "scipy>=1.8.0",
        "lifelines>=0.27.0",
        "openpyxl>=3.0.0"
    ]
    
    print("🔍 Checking dependencies...")
    
    for package in required_packages:
        package_name = package.split('>=')[0]
        try:
            __import__(package_name)
            print(f"   ✅ {package_name} already installed")
        except ImportError:
            print(f"   📦 Installing {package}...")
            if install_package(package):
                print(f"   ✅ {package_name} installed successfully")
            else:
                print(f"   ❌ Failed to install {package_name}")
                return False
    
    return True

# Install dependencies first
if not check_and_install_dependencies():
    print("❌ Failed to install required dependencies")
    sys.exit(1)

# Now import the packages
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from PIL import Image
from pathlib import Path
import shutil
import argparse
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data(clustering_file, survival_file, survival_threshold_months=12):
    """Load and prepare clustering and survival data with cancer filtering"""
    print("📂 Loading clustering results...")
    clustering_df = pd.read_csv(clustering_file)
    
    print("📂 Loading survival data...")
    if survival_file.endswith('.xlsx'):
        survival_df = pd.read_excel(survival_file)
    else:
        survival_df = pd.read_csv(survival_file)
    
    # Display initial data structure
    print(f"\n📊 Clustering data shape: {clustering_df.shape}")
    print(f"   Total cells: {len(clustering_df):,}")
    print(f"   Unique clusters: {clustering_df['cluster'].nunique()}")
    
    # Check if diagnostic column exists, if not extract it
    if 'diagnostic' not in clustering_df.columns:
        print("   🔍 Extracting diagnostic from tile_filename...")
        def extract_diagnostic_from_path(path):
            """Extract diagnostic from tile filename path"""
            path_str = str(path).lower()
            
            # Check for cancer indicators
            cancer_indicators = ['cancer', 'adenocarcinoma', 'carcinoma', 'malignant', 'tumor']
            no_cancer_indicators = ['no_cancer', 'nocancer', 'normal', 'benign', 'healthy']
            
            for indicator in cancer_indicators:
                if indicator in path_str:
                    return 'cancer'
            
            for indicator in no_cancer_indicators:
                if indicator in path_str:
                    return 'no_cancer'
            
            return 'unknown'
        
        clustering_df['diagnostic'] = clustering_df['tile_filename'].apply(extract_diagnostic_from_path)
    
    # Display diagnostic distribution
    print(f"\n📊 Diagnostic distribution:")
    for diag, count in clustering_df['diagnostic'].value_counts().items():
        percentage = (count / len(clustering_df)) * 100
        print(f"   {diag}: {count:,} cells ({percentage:.1f}%)")
    
    # FILTER OUT NON-CANCERS
    print(f"\n🔥 FILTERING OUT NON-CANCERS...")
    initial_count = len(clustering_df)
    clustering_df = clustering_df[clustering_df['diagnostic'] == 'cancer'].copy()
    final_count = len(clustering_df)
    
    print(f"   ✅ Filtered from {initial_count:,} to {final_count:,} cells")
    print(f"   ✅ Removed {initial_count - final_count:,} non-cancer cells")
    
    if final_count == 0:
        print("   ❌ No cancer cases found! Check diagnostic extraction.")
        return None, None, None
    
    # Extract case ID from slide names for matching
    print("\n🔗 Extracting case IDs...")
    clustering_df['case_id'] = clustering_df['slide_name'].str.extract(r'(\d+HI\d+)', expand=False)
    
    # Prepare survival data
    print(f"\n📊 Survival data shape: {survival_df.shape}")
    print(f"   Columns: {list(survival_df.columns)}")
    
    # Use PATHID as case ID (format: 22HI049392)
    if 'PATHID' in survival_df.columns:
        survival_df['case_id'] = survival_df['PATHID']
    else:
        print("   ❌ PATHID column not found in survival data")
        return None, None, None
    
    # Clean survival data
    survival_df['death_event'] = survival_df['DEATH'].fillna(0).astype(int)
    survival_df['follow_up_months'] = survival_df['MONTHS_FU'].fillna(0)
    
    # CREATE SURVIVAL GROUPS (Good vs Bad)
    print(f"\n🎯 CREATING SURVIVAL GROUPS (threshold: {survival_threshold_months} months)...")
    
    # Define survival groups
    def categorize_survival(row):
        if row['death_event'] == 1:
            # Patient died
            if row['follow_up_months'] >= survival_threshold_months:
                return 'good_survival'  # Lived >= threshold before death
            else:
                return 'bad_survival'   # Died < threshold
        else:
            # Patient alive at last follow-up
            if row['follow_up_months'] >= survival_threshold_months:
                return 'good_survival'  # Alive >= threshold
            else:
                return 'censored'       # Alive but < threshold (censored)
    
    survival_df['survival_group'] = survival_df.apply(categorize_survival, axis=1)
    
    # Display survival groups
    print(f"   📊 Survival groups:")
    for group, count in survival_df['survival_group'].value_counts().items():
        percentage = (count / len(survival_df)) * 100
        print(f"      {group}: {count} cases ({percentage:.1f}%)")
    
    # Match cases between clustering and survival data
    print("\n🔗 Matching cases...")
    clustering_cases = set(clustering_df['case_id'].dropna())
    survival_cases = set(survival_df['case_id'].dropna())
    
    matched_cases = clustering_cases.intersection(survival_cases)
    print(f"   Clustering cases: {len(clustering_cases)}")
    print(f"   Survival cases: {len(survival_cases)}")
    print(f"   Matched cases: {len(matched_cases)}")
    
    if len(matched_cases) == 0:
        print("   ❌ No matched cases found!")
        return None, None, None
    
    # Filter to matched cases only
    clustering_matched = clustering_df[clustering_df['case_id'].isin(matched_cases)].copy()
    survival_matched = survival_df[survival_df['case_id'].isin(matched_cases)].copy()
    
    print(f"   ✅ Final matched dataset: {len(clustering_matched):,} cells from {len(matched_cases)} cases")
    
    return clustering_matched, survival_matched, matched_cases

def calculate_cluster_proportions(clustering_df):
    """Calculate cluster proportions per case"""
    print("\n📊 Calculating cluster proportions per case...")
    
    # Group by case and cluster
    cluster_counts = clustering_df.groupby(['case_id', 'cluster']).size().reset_index(name='cell_count')
    
    # Calculate total cells per case
    total_cells = clustering_df.groupby('case_id').size().reset_index(name='total_cells')
    
    # Merge and calculate proportions
    cluster_proportions = cluster_counts.merge(total_cells, on='case_id')
    cluster_proportions['proportion'] = cluster_proportions['cell_count'] / cluster_proportions['total_cells']
    
    # Pivot to get clusters as columns
    proportions_wide = cluster_proportions.pivot(index='case_id', columns='cluster', values='proportion').fillna(0)
    
    print(f"   ✅ Calculated proportions for {len(proportions_wide)} cases")
    print(f"   ✅ {len(proportions_wide.columns)} clusters analyzed")
    
    return proportions_wide

def perform_survival_cluster_analysis(proportions_df, survival_df):
    """Perform cluster analysis comparing good vs bad survival"""
    print("\n🔬 Performing Survival-Cluster Analysis...")
    
    # Merge survival data with cluster proportions
    analysis_df = proportions_df.merge(survival_df[['case_id', 'survival_group', 'follow_up_months', 'death_event']], on='case_id')
    
    # Filter out censored cases for main analysis
    analysis_df_main = analysis_df[analysis_df['survival_group'] != 'censored'].copy()
    
    print(f"   📊 Cases for analysis: {len(analysis_df_main)}")
    print(f"   📊 Good survival: {sum(analysis_df_main['survival_group'] == 'good_survival')}")
    print(f"   📊 Bad survival: {sum(analysis_df_main['survival_group'] == 'bad_survival')}")
    
    # Get cluster columns
    cluster_cols = [col for col in proportions_df.columns if str(col).isdigit()]
    
    results = []
    
    for cluster in cluster_cols:
        print(f"\n   🔍 Analyzing Cluster {cluster}...")
        
        # Compare cluster proportions between good and bad survival
        good_survival_props = analysis_df_main[analysis_df_main['survival_group'] == 'good_survival'][cluster]
        bad_survival_props = analysis_df_main[analysis_df_main['survival_group'] == 'bad_survival'][cluster]
        
        if len(good_survival_props) == 0 or len(bad_survival_props) == 0:
            print(f"      ⚠️ Skipping cluster {cluster} (empty groups)")
            continue
        
        # Mann-Whitney U test (non-parametric)
        try:
            statistic, p_value = mannwhitneyu(good_survival_props, bad_survival_props, alternative='two-sided')
            
            # Calculate effect size (Cohen's d approximation)
            mean_good = good_survival_props.mean()
            mean_bad = bad_survival_props.mean()
            pooled_std = np.sqrt(((good_survival_props.var() + bad_survival_props.var()) / 2))
            effect_size = (mean_good - mean_bad) / pooled_std if pooled_std > 0 else 0
            
            # Median split analysis for chi-square
            median_prop = analysis_df_main[cluster].median()
            analysis_df_main[f'{cluster}_high'] = analysis_df_main[cluster] > median_prop
            
            # Chi-square test
            contingency = pd.crosstab(analysis_df_main['survival_group'], analysis_df_main[f'{cluster}_high'])
            chi2, chi2_p, dof, expected = chi2_contingency(contingency)
            
            # Effect size (Cramer's V)
            n = contingency.sum().sum()
            cramers_v = np.sqrt(chi2 / (n * (min(contingency.shape) - 1)))
            
            results.append({
                'cluster': cluster,
                'mann_whitney_u': statistic,
                'mann_whitney_p': p_value,
                'effect_size_d': effect_size,
                'good_survival_mean': mean_good,
                'bad_survival_mean': mean_bad,
                'good_survival_median': good_survival_props.median(),
                'bad_survival_median': bad_survival_props.median(),
                'chi2_statistic': chi2,
                'chi2_p_value': chi2_p,
                'cramers_v': cramers_v,
                'n_good_survival': len(good_survival_props),
                'n_bad_survival': len(bad_survival_props),
                'significant_mw': p_value < 0.05,
                'significant_chi2': chi2_p < 0.05,
                'favors': 'good_survival' if mean_good > mean_bad else 'bad_survival'
            })
            
            print(f"      Mann-Whitney U p = {p_value:.3f}")
            print(f"      Chi-square p = {chi2_p:.3f}")
            print(f"      Effect size (d) = {effect_size:.3f}")
            print(f"      Good survival mean: {mean_good:.3f}, Bad survival mean: {mean_bad:.3f}")
            
        except Exception as e:
            print(f"      ❌ Error analyzing cluster {cluster}: {e}")
            continue
    
    results_df = pd.DataFrame(results)
    
    if len(results_df) > 0:
        # Multiple testing correction
        results_df['mann_whitney_p_bonferroni'] = results_df['mann_whitney_p'] * len(results_df)
        results_df['chi2_p_bonferroni'] = results_df['chi2_p_value'] * len(results_df)
        results_df['significant_mw_bonferroni'] = results_df['mann_whitney_p_bonferroni'] < 0.05
        results_df['significant_chi2_bonferroni'] = results_df['chi2_p_bonferroni'] < 0.05
        
        # Sort by p-value
        results_df = results_df.sort_values('mann_whitney_p')
        
        print(f"\n   ✅ Significant Mann-Whitney associations (p < 0.05): {results_df['significant_mw'].sum()}")
        print(f"   ✅ Significant Chi-square associations (p < 0.05): {results_df['significant_chi2'].sum()}")
        print(f"   ✅ Significant after Bonferroni correction: {results_df['significant_mw_bonferroni'].sum()}")
    
    return results_df, analysis_df_main

def create_survival_visualizations(analysis_df, results_df, output_dir):
    """Create comprehensive survival-focused visualizations"""
    print("\n🎨 Creating survival visualizations...")
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8')
    
    # Get cluster columns
    cluster_cols = [col for col in analysis_df.columns if str(col).isdigit()]
    
    # 1. Cluster proportions comparison (good vs bad survival)
    plt.figure(figsize=(15, 8))
    
    # Calculate mean proportions by survival group
    heatmap_data = analysis_df.groupby('survival_group')[cluster_cols].mean()
    
    sns.heatmap(heatmap_data.T, annot=True, fmt='.3f', cmap='RdYlBu_r', 
                cbar_kws={'label': 'Mean Proportion'})
    plt.title('Cluster Proportions: Good vs Bad Survival')
    plt.xlabel('Survival Group')
    plt.ylabel('Cluster')
    plt.tight_layout()
    plt.savefig(output_path / 'cluster_proportions_survival_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Statistical results visualization
    if len(results_df) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Mann-Whitney U results
        colors = ['red' if sig else 'gray' for sig in results_df['significant_mw']]
        bars = axes[0,0].bar(range(len(results_df)), -np.log10(results_df['mann_whitney_p']), color=colors)
        axes[0,0].axhline(y=-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p = 0.05')
        axes[0,0].set_xlabel('Cluster')
        axes[0,0].set_ylabel('-log10(p-value)')
        axes[0,0].set_title('Mann-Whitney U Test Results')
        axes[0,0].set_xticks(range(len(results_df)))
        axes[0,0].set_xticklabels([f"C{int(c)}" for c in results_df['cluster']], rotation=45)
        axes[0,0].legend()
        
        # Effect sizes
        colors = ['red' if sig else 'gray' for sig in results_df['significant_mw']]
        bars = axes[0,1].bar(range(len(results_df)), results_df['effect_size_d'], color=colors)
        axes[0,1].axhline(y=0, color='black', linestyle='-', alpha=0.7)
        axes[0,1].set_xlabel('Cluster')
        axes[0,1].set_ylabel('Effect Size (Cohen\'s d)')
        axes[0,1].set_title('Effect Sizes')
        axes[0,1].set_xticks(range(len(results_df)))
        axes[0,1].set_xticklabels([f"C{int(c)}" for c in results_df['cluster']], rotation=45)
        
        # Mean proportions comparison
        x_pos = np.arange(len(results_df))
        width = 0.35
        
        axes[1,0].bar(x_pos - width/2, results_df['good_survival_mean'], width, 
                     label='Good Survival', color='green', alpha=0.7)
        axes[1,0].bar(x_pos + width/2, results_df['bad_survival_mean'], width, 
                     label='Bad Survival', color='red', alpha=0.7)
        axes[1,0].set_xlabel('Cluster')
        axes[1,0].set_ylabel('Mean Proportion')
        axes[1,0].set_title('Mean Cluster Proportions by Survival Group')
        axes[1,0].set_xticks(x_pos)
        axes[1,0].set_xticklabels([f"C{int(c)}" for c in results_df['cluster']], rotation=45)
        axes[1,0].legend()
        
        # Survival group distribution
        survival_counts = analysis_df['survival_group'].value_counts()
        colors = ['green', 'red']
        wedges, texts, autotexts = axes[1,1].pie(survival_counts.values, labels=survival_counts.index, 
                                                autopct='%1.1f%%', colors=colors)
        axes[1,1].set_title('Survival Group Distribution')
        
        plt.tight_layout()
        plt.savefig(output_path / 'survival_statistical_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 3. Individual cluster distributions
    if len(results_df) > 0:
        # Show top 6 most significant clusters
        top_clusters = results_df.head(6)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, (_, row) in enumerate(top_clusters.iterrows()):
            if i >= 6:
                break
                
            cluster = int(row['cluster'])
            
            # Box plot for this cluster
            good_data = analysis_df[analysis_df['survival_group'] == 'good_survival'][cluster]
            bad_data = analysis_df[analysis_df['survival_group'] == 'bad_survival'][cluster]
            
            axes[i].boxplot([good_data, bad_data], labels=['Good Survival', 'Bad Survival'])
            axes[i].set_title(f'Cluster {cluster} (p={row["mann_whitney_p"]:.3f})')
            axes[i].set_ylabel('Proportion')
            
            # Add significance indicator
            if row['significant_mw']:
                axes[i].text(0.5, 0.95, '***' if row['mann_whitney_p'] < 0.001 else '**' if row['mann_whitney_p'] < 0.01 else '*',
                           transform=axes[i].transAxes, ha='center', va='top', fontsize=16, color='red')
        
        plt.tight_layout()
        plt.savefig(output_path / 'top_clusters_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"   ✅ Visualizations saved to {output_path}")

def _create_survival_plot_for_cluster(cluster_row, analysis_df, output_dir):
    """Create a survival curve plot for a specific cluster"""
    
    cluster_id = int(cluster_row['cluster'])
    
    # Median split
    median_prop = analysis_df[cluster_id].median()
    analysis_df_copy = analysis_df.copy()
    analysis_df_copy[f'cluster_{cluster_id}_high'] = analysis_df_copy[cluster_id] > median_prop
    
    # Create survival groups
    high_group = analysis_df_copy[analysis_df_copy[f'cluster_{cluster_id}_high']]
    low_group = analysis_df_copy[~analysis_df_copy[f'cluster_{cluster_id}_high']]
    
    if len(high_group) == 0 or len(low_group) == 0:
        return None
    
    try:
        from lifelines import KaplanMeierFitter
        from lifelines.statistics import logrank_test
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(8, 5))
        
        # High proportion group
        kmf_high = KaplanMeierFitter()
        kmf_high.fit(high_group['follow_up_months'], high_group['death_event'], 
                     label=f'High Cluster {cluster_id} (n={len(high_group)})')
        kmf_high.plot_survival_function(color='red', linewidth=2)
        
        # Low proportion group
        kmf_low = KaplanMeierFitter()
        kmf_low.fit(low_group['follow_up_months'], low_group['death_event'], 
                    label=f'Low Cluster {cluster_id} (n={len(low_group)})')
        kmf_low.plot_survival_function(color='blue', linewidth=2)
        
        # Log-rank test
        try:
            logrank_result = logrank_test(high_group['follow_up_months'], low_group['follow_up_months'],
                                        high_group['death_event'], low_group['death_event'])
            p_value = logrank_result.p_value
        except:
            p_value = np.nan
        
        plt.title(f'Survival Curves - Cluster {cluster_id}\n(Log-rank p={p_value:.3f})', fontsize=14)
        plt.xlabel('Follow-up Time (months)', fontsize=12)
        plt.ylabel('Survival Probability', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        plot_path = output_dir / f'survival_curve_cluster_{cluster_id:02d}.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return plot_path.name
        
    except Exception as e:
        print(f"   ⚠️  Failed to create survival plot for cluster {cluster_id}: {e}")
        return None

def _create_interactive_survival_cluster_html(cluster_row, image_files, output_dir, survival_type, analysis_df=None):
    """Create an interactive HTML page for a single cluster with 50 tiles and survival data"""
    
    cluster_id = cluster_row['cluster']
    
    # Create survival plot if analysis_df is provided
    survival_plot = None
    if analysis_df is not None:
        survival_plot = _create_survival_plot_for_cluster(cluster_row, analysis_df, output_dir)
    
    # Limit to max 50 images for display
    display_images = image_files[:50]
    
    # Create images directory for this cluster
    images_dir = output_dir / 'images' / f'cluster_{cluster_id:02d}'
    images_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy images to the HTML directory
    copied_images = []
    for img_path in display_images:
        dest_path = images_dir / img_path.name
        try:
            shutil.copy2(img_path, dest_path)
            copied_images.append(dest_path)
        except Exception as e:
            print(f"   ⚠️  Failed to copy {img_path.name}: {e}")
            continue
    
    # Create HTML content with compact design
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Cluster {cluster_id:02d} - {survival_type.replace('_', ' ').title()} Associated</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 0;
                padding: 10px;
                background-color: #f5f5f5;
                font-size: 13px;
            }}
            .header {{
                text-align: center;
                margin-bottom: 15px;
                padding: 12px;
                background: linear-gradient(135deg, {'#28a745 0%, #20c997 100%' if survival_type == 'good_survival' else '#dc3545 0%, #fd7e14 100%'});
                color: white;
                border-radius: 8px;
            }}
            .header h1 {{
                margin: 0;
                font-size: 20px;
            }}
            .header p {{
                margin: 5px 0 0 0;
                font-size: 12px;
            }}
            .content-grid {{
                display: grid;
                grid-template-columns: 1fr 350px;
                gap: 15px;
                margin-bottom: 15px;
            }}
            .left-panel {{
                min-height: 400px;
            }}
            .right-panel {{
                background: white;
                border-radius: 8px;
                padding: 15px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            }}
            .survival-plot {{
                width: 100%;
                max-width: 320px;
                border-radius: 5px;
                margin-bottom: 15px;
            }}
            .survival-metrics {{
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 8px;
                margin-bottom: 15px;
            }}
            .metric-card {{
                background: white;
                padding: 8px;
                border-radius: 5px;
                box-shadow: 0 1px 4px rgba(0,0,0,0.1);
                text-align: center;
            }}
            .metric-card.{'good' if survival_type == 'good_survival' else 'bad'} {{
                border-top: 2px solid {'#28a745' if survival_type == 'good_survival' else '#dc3545'};
            }}
            .stat-value {{
                font-size: 14px;
                font-weight: bold;
                color: #333;
            }}
            .stat-label {{
                font-size: 10px;
                color: #666;
                margin-top: 3px;
            }}
            .tiles-container {{
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(80px, 1fr));
                gap: 6px;
            }}
            .tile {{
                background: white;
                border-radius: 5px;
                overflow: hidden;
                box-shadow: 0 1px 4px rgba(0,0,0,0.1);
                transition: transform 0.2s, box-shadow 0.2s;
            }}
            .tile:hover {{
                transform: translateY(-1px);
                box-shadow: 0 2px 8px rgba(0,0,0,0.2);
            }}
            .tile img {{
                width: 100%;
                height: 80px;
                object-fit: cover;
                display: block;
            }}
            .tile-info {{
                padding: 4px;
                text-align: center;
                font-size: 8px;
                color: #666;
                background: #fafafa;
            }}
            .significance-badge {{
                display: inline-block;
                padding: 3px 8px;
                border-radius: 12px;
                font-size: 10px;
                font-weight: bold;
                margin: 3px;
            }}
            .significant {{ background: #e8f5e8; color: #4a8a4a; }}
            .not-significant {{ background: #ffeaea; color: #d64545; }}
            .{'good-survival' if survival_type == 'good_survival' else 'bad-survival'} {{
                border-left: 3px solid {'#28a745' if survival_type == 'good_survival' else '#dc3545'};
            }}
            @media (max-width: 1000px) {{
                .content-grid {{
                    grid-template-columns: 1fr;
                }}
                .right-panel {{
                    order: -1;
                }}
            }}
        </style>
    </head>
    <body>
        <div class="header {'good-survival' if survival_type == 'good_survival' else 'bad-survival'}">
            <h1>🔬 Cluster {cluster_id:02d} - {survival_type.replace('_', ' ').title()} Associated</h1>
            <p>Survival Analysis - {len(copied_images)} Representative Cell Tiles</p>
        </div>
        
        <div class="content-grid">
            <div class="left-panel">
                <div class="tiles-container">"""
    
    # Add tiles using copied images
    for i, img_path in enumerate(copied_images):
        filename = img_path.name
        # Extract potential diagnostic info from filename
        tile_type = "Cancer" if "cancer" in filename.lower() else "Cell"
        
        # Use relative path to image
        relative_img_path = f"images/cluster_{cluster_id:02d}/{img_path.name}"
        
        html_content += f"""
                    <div class="tile">
                        <img src="{relative_img_path}" alt="Tile {i+1}" loading="lazy">
                        <div class="tile-info">
                            T{i+1:02d}
                        </div>
                    </div>"""
    
    html_content += """
                </div>
            </div>
            
            <div class="right-panel">"""
    
    # Add survival plot if available
    if survival_plot:
        html_content += f"""
                <img src="{survival_plot}" alt="Survival Curve" class="survival-plot">"""
    
    html_content += """
                <div class="survival-metrics">"""
    
    # Add survival-specific statistics in compact format
    if not pd.isna(cluster_row['mann_whitney_p']):
        html_content += f"""
                    <div class="metric-card {'good' if survival_type == 'good_survival' else 'bad'}">
                        <div class="stat-value">{cluster_row['mann_whitney_p']:.2e}</div>
                        <div class="stat-label">Mann-Whitney p</div>
                    </div>"""
    
    if not pd.isna(cluster_row['effect_size_d']):
        effect_direction = "↑" if cluster_row['effect_size_d'] > 0 else "↓"
        html_content += f"""
                    <div class="metric-card {'good' if survival_type == 'good_survival' else 'bad'}">
                        <div class="stat-value">{effect_direction} {abs(cluster_row['effect_size_d']):.3f}</div>
                        <div class="stat-label">Effect Size</div>
                    </div>"""
    
    if not pd.isna(cluster_row['good_survival_mean']):
        html_content += f"""
                    <div class="metric-card good">
                        <div class="stat-value">{cluster_row['good_survival_mean']:.3f}</div>
                        <div class="stat-label">Good Surv Mean</div>
                    </div>
                    <div class="metric-card bad">
                        <div class="stat-value">{cluster_row['bad_survival_mean']:.3f}</div>
                        <div class="stat-label">Bad Surv Mean</div>
                    </div>"""
    
    if not pd.isna(cluster_row['good_survival_median']):
        html_content += f"""
                    <div class="metric-card good">
                        <div class="stat-value">{cluster_row['good_survival_median']:.3f}</div>
                        <div class="stat-label">Good Surv Med</div>
                    </div>
                    <div class="metric-card bad">
                        <div class="stat-value">{cluster_row['bad_survival_median']:.3f}</div>
                        <div class="stat-label">Bad Surv Med</div>
                    </div>"""
    
    html_content += """
                </div>"""
    
    # Add significance badge
    if not pd.isna(cluster_row['mann_whitney_p']):
        significance = "✅ SIGNIFICANT" if cluster_row['significant_mw'] else "❌ Not significant"
        significance_class = "significant" if cluster_row['significant_mw'] else "not-significant"
        html_content += f"""
                <div style="text-align: center; margin-bottom: 10px;">
                    <span class="significance-badge {significance_class}">{significance}</span>"""
        
        if 'significant_mw_bonferroni' in cluster_row and cluster_row['significant_mw_bonferroni']:
            html_content += f"""<br><span class="significance-badge significant">Bonferroni Corrected</span>"""
        
        html_content += """
                </div>"""
    
    html_content += f"""
                <div style="text-align: center; padding: 10px; background: #f9f9f9; border-radius: 5px; font-size: 11px; color: #666;">
                    <strong>Cluster {cluster_id:02d}</strong> shows association with <strong>{survival_type.replace('_', ' ')}</strong>.<br>
                    {len(copied_images)} representative cell tiles from cancer tissues.
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    
    # Save HTML file
    output_file = output_dir / f"cluster_{cluster_id:02d}_{survival_type}_survival_interactive.html"
    with open(output_file, 'w') as f:
        f.write(html_content)
    
    print(f"   🌐 Created interactive survival HTML for Cluster {cluster_id} ({survival_type})")
    return output_file

def _create_survival_cluster_index_html(output_dir, cluster_info, total_cases, good_cases, bad_cases, results_df=None):
    """Create an interactive HTML index file with navigation for survival cluster visualizations"""
    
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>🔬 Interactive Survival Cluster Analysis</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 0;
                padding: 0;
                background: linear-gradient(135deg, #28a745 0%, #20c997 50%, #dc3545 100%);
                min-height: 100vh;
                font-size: 13px;
            }}
            .header {{
                text-align: center;
                padding: 15px 10px;
                color: white;
            }}
            .header h1 {{
                margin: 0;
                font-size: 22px;
            }}
            .header p {{
                margin: 5px 0 0 0;
                font-size: 14px;
            }}
            .main-container {{
                max-width: 1400px;
                margin: 0 auto;
                background: white;
                border-radius: 10px 10px 0 0;
                min-height: calc(100vh - 80px);
            }}
            .navigation {{
                position: sticky;
                top: 0;
                background: #2c3e50;
                color: white;
                padding: 8px;
                border-radius: 10px 10px 0 0;
                z-index: 100;
                box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            }}
            .nav-title {{
                text-align: center;
                margin-bottom: 8px;
                font-size: 14px;
                font-weight: bold;
            }}
            .cluster-nav {{
                display: flex;
                flex-wrap: wrap;
                justify-content: center;
                gap: 4px;
                max-height: 120px;
                overflow-y: auto;
                padding: 8px;
                background: rgba(255,255,255,0.1);
                border-radius: 6px;
            }}
            .cluster-button {{
                padding: 4px 8px;
                border: none;
                border-radius: 15px;
                cursor: pointer;
                font-size: 11px;
                font-weight: bold;
                transition: all 0.3s;
                text-decoration: none;
                color: white;
                min-width: 45px;
                text-align: center;
                position: relative;
            }}
            .cluster-button.good_survival {{
                background: #28a745;
            }}
            .cluster-button.bad_survival {{
                background: #dc3545;
            }}
            .cluster-button.significant {{
                box-shadow: 0 0 8px rgba(255,255,0,0.6);
                border: 2px solid #ffd700;
            }}
            .cluster-button.significant::after {{
                content: '★';
                position: absolute;
                top: -3px;
                right: -3px;
                font-size: 8px;
                color: #ffd700;
            }}
            .cluster-button:hover {{
                transform: translateY(-1px);
                box-shadow: 0 3px 8px rgba(0,0,0,0.3);
            }}
            .content-frame {{
                width: 100%;
                height: calc(100vh - 160px);
                border: none;
                background: white;
            }}
            .stats-summary {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
                gap: 10px;
                padding: 10px;
                background: #f8f9fa;
                font-size: 12px;
            }}
            .stat-card {{
                background: white;
                padding: 12px;
                border-radius: 6px;
                text-align: center;
                box-shadow: 0 1px 4px rgba(0,0,0,0.1);
            }}
            .stat-number {{
                font-size: 18px;
                font-weight: bold;
                color: #2c3e50;
            }}
            .stat-label {{
                color: #666;
                margin-top: 3px;
                font-size: 11px;
            }}
        </style>
        <script>
            function loadCluster(file) {{
                document.getElementById('contentFrame').src = file;
                
                // Update button states
                document.querySelectorAll('.cluster-button').forEach(btn => {{
                    btn.style.opacity = '0.7';
                    btn.style.transform = 'scale(0.95)';
                }});
                
                // Highlight current button
                const currentBtn = document.querySelector(`[onclick="loadCluster('${{file}}')"]`);
                if (currentBtn) {{
                    currentBtn.style.opacity = '1';
                    currentBtn.style.transform = 'scale(1.05)';
                }}
            }}
            
            function loadFirstCluster() {{
                const firstButton = document.querySelector('.cluster-button');
                if (firstButton) {{
                    firstButton.click();
                }}
            }}
            
            // Keyboard navigation
            document.addEventListener('keydown', function(e) {{
                const buttons = Array.from(document.querySelectorAll('.cluster-button'));
                const currentIndex = buttons.findIndex(btn => btn.style.transform === 'scale(1.05)');
                
                if (e.key === 'ArrowLeft' && currentIndex > 0) {{
                    buttons[currentIndex - 1].click();
                }} else if (e.key === 'ArrowRight' && currentIndex < buttons.length - 1) {{
                    buttons[currentIndex + 1].click();
                }}
            }});
        </script>
    </head>
    <body>
        <div class="header">
            <h1>🔬 Interactive Survival Cluster Analysis</h1>
            <p>Pancreatic Cancer Histopathology - Survival Outcome Associations</p>
        </div>
        
        <div class="main-container">
            <div class="navigation">
                <div class="nav-title">💊 Navigate Survival Clusters (Use ← → arrows or click)</div>
                <div class="cluster-nav">"""
    
    # Add navigation buttons with significance highlighting
    good_count = sum(1 for c in cluster_info if c['survival_type'] == 'good_survival')
    bad_count = sum(1 for c in cluster_info if c['survival_type'] == 'bad_survival')
    
    # Get significant clusters if results_df is provided
    significant_clusters = set()
    if results_df is not None:
        significant_clusters = set(results_df[results_df['significant_mw']]['cluster'].astype(int))
    
    for cluster in sorted(cluster_info, key=lambda x: x['id']):
        emoji = "🟢" if cluster['survival_type'] == 'good_survival' else "🔴"
        label = "Good Survival" if cluster['survival_type'] == 'good_survival' else "Bad Survival"
        
        # Add significant class if cluster is significant
        significant_class = " significant" if cluster['id'] in significant_clusters else ""
        significance_note = " (Significant)" if cluster['id'] in significant_clusters else ""
        
        html_content += f"""
                    <button class="cluster-button {cluster['survival_type']}{significant_class}" 
                            onclick="loadCluster('{cluster['file']}')"
                            title="Cluster {cluster['id']:02d} - {label} Associated{significance_note}">
                        {emoji} C{cluster['id']:02d}
                    </button>"""
    
    html_content += f"""
                </div>
            </div>
            
            <iframe id="contentFrame" class="content-frame" src="about:blank"></iframe>
            
            <div class="stats-summary">
                <div class="stat-card">
                    <div class="stat-number">{len(cluster_info)}</div>
                    <div class="stat-label">Analyzed Clusters</div>
                </div>
                <div class="stat-card">
                    <div class="stat-number">{good_count}</div>
                    <div class="stat-label">Good Survival Associated</div>
                </div>
                <div class="stat-card">
                    <div class="stat-number">{bad_count}</div>
                    <div class="stat-label">Bad Survival Associated</div>
                </div>
                <div class="stat-card">
                    <div class="stat-number">{total_cases}</div>
                    <div class="stat-label">Total Cases</div>
                </div>
                <div class="stat-card">
                    <div class="stat-number">{good_cases}</div>
                    <div class="stat-label">Good Survival Cases</div>
                </div>
                <div class="stat-card">
                    <div class="stat-number">{bad_cases}</div>
                    <div class="stat-label">Bad Survival Cases</div>
                </div>
            </div>
        </div>
        
        <script>
            // Load first cluster automatically
            window.onload = function() {{
                setTimeout(loadFirstCluster, 500);
            }}
        </script>
    </body>
    </html>
    """
    
    # Save HTML file
    with open(output_dir / 'survival_index.html', 'w') as f:
        f.write(html_content)
    
    print(f"      📄 Created interactive survival index.html with navigation for {len(cluster_info)} clusters")

def create_interactive_survival_visualizations(analysis_df, results_df, output_dir, cluster_samples_dir=None):
    """Create interactive HTML visualizations for survival cluster analysis"""
    print("\n🌐 Creating interactive survival visualizations...")
    
    output_path = Path(output_dir)
    interactive_dir = output_path / 'interactive_survival_clusters'
    interactive_dir.mkdir(parents=True, exist_ok=True)
    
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
        print(f"   ⚠️  Cluster samples directory not found. Skipping interactive visualizations.")
        return
    
    cluster_samples_path = Path(cluster_samples_dir)
    print(f"   📁 Using cluster samples from: {cluster_samples_path}")
    
    cluster_info = []
    successful_viz = 0
    
    # Process all clusters from results
    for _, cluster_row in results_df.iterrows():
        cluster_id = int(cluster_row['cluster'])
        survival_type = cluster_row['favors']  # 'good_survival' or 'bad_survival'
        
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
        
        # Create interactive HTML page with survival plots
        html_file = _create_interactive_survival_cluster_html(
            cluster_row, image_files, interactive_dir, survival_type, analysis_df
        )
        
        cluster_info.append({
            'id': cluster_id,
            'survival_type': survival_type,
            'file': html_file.name,
            'significant': cluster_row['significant_mw']
        })
        
        successful_viz += 1
    
    # Create index page with navigation
    if cluster_info:
        total_cases = len(analysis_df)
        good_cases = sum(analysis_df['survival_group'] == 'good_survival')
        bad_cases = sum(analysis_df['survival_group'] == 'bad_survival')
        
        _create_survival_cluster_index_html(
            interactive_dir, cluster_info, total_cases, good_cases, bad_cases, results_df
        )
    
    print(f"   ✅ Interactive survival visualizations completed!")
    print(f"   📊 Created {successful_viz} cluster visualizations")
    print(f"   🌐 Open: {interactive_dir}/survival_index.html")

def create_kaplan_meier_by_clusters(analysis_df, results_df, output_dir):
    """Create Kaplan-Meier curves for top significant clusters"""
    print("\n📈 Creating Kaplan-Meier curves for top clusters...")
    
    output_path = Path(output_dir)
    
    # Get top 5 significant clusters
    significant_clusters = results_df[results_df['significant_mw']].head(5)
    
    if len(significant_clusters) == 0:
        print("   ⚠️ No significant clusters for Kaplan-Meier analysis")
        return
    
    for _, row in significant_clusters.iterrows():
        cluster = int(row['cluster'])
        
        # Median split
        median_prop = analysis_df[cluster].median()
        analysis_df[f'cluster_{cluster}_high'] = analysis_df[cluster] > median_prop
        
        # Create survival groups
        high_group = analysis_df[analysis_df[f'cluster_{cluster}_high']]
        low_group = analysis_df[~analysis_df[f'cluster_{cluster}_high']]
        
        if len(high_group) == 0 or len(low_group) == 0:
            continue
        
        # Create Kaplan-Meier plot
        plt.figure(figsize=(10, 6))
        
        # High proportion group
        kmf_high = KaplanMeierFitter()
        kmf_high.fit(high_group['follow_up_months'], high_group['death_event'], 
                     label=f'High Cluster {cluster} (n={len(high_group)})')
        kmf_high.plot()
        
        # Low proportion group
        kmf_low = KaplanMeierFitter()
        kmf_low.fit(low_group['follow_up_months'], low_group['death_event'], 
                    label=f'Low Cluster {cluster} (n={len(low_group)})')
        kmf_low.plot()
        
        # Log-rank test
        try:
            logrank_result = logrank_test(high_group['follow_up_months'], low_group['follow_up_months'],
                                        high_group['death_event'], low_group['death_event'])
            p_value = logrank_result.p_value
        except:
            p_value = np.nan
        
        plt.title(f'Kaplan-Meier Survival Curves - Cluster {cluster}\n(Log-rank p={p_value:.3f})')
        plt.xlabel('Follow-up Time (months)')
        plt.ylabel('Survival Probability')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.savefig(output_path / f'kaplan_meier_cluster_{cluster}.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Kaplan-Meier curve saved for Cluster {cluster}")

def save_results(analysis_df, results_df, output_dir):
    """Save all analysis results"""
    print("\n💾 Saving results...")
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Save main results
    results_df.to_csv(output_path / 'survival_cluster_analysis_results.csv', index=False)
    
    # Save analysis dataset
    analysis_df.to_csv(output_path / 'analysis_dataset.csv', index=False)
    
    # Create summary report
    summary = {
        'analysis_date': pd.Timestamp.now().isoformat(),
        'total_cases': len(analysis_df),
        'good_survival_cases': int(sum(analysis_df['survival_group'] == 'good_survival')),
        'bad_survival_cases': int(sum(analysis_df['survival_group'] == 'bad_survival')),
        'total_clusters': len([col for col in analysis_df.columns if str(col).isdigit()]),
        'significant_mann_whitney': int(results_df['significant_mw'].sum()) if len(results_df) > 0 else 0,
        'significant_chi2': int(results_df['significant_chi2'].sum()) if len(results_df) > 0 else 0,
        'significant_bonferroni': int(results_df['significant_mw_bonferroni'].sum()) if len(results_df) > 0 else 0,
        'top_clusters_good_survival': results_df[results_df['favors'] == 'good_survival']['cluster'].tolist()[:5] if len(results_df) > 0 else [],
        'top_clusters_bad_survival': results_df[results_df['favors'] == 'bad_survival']['cluster'].tolist()[:5] if len(results_df) > 0 else []
    }
    
    import json
    with open(output_path / 'analysis_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"   ✅ Results saved to {output_path}")
    print(f"   📊 {summary['significant_mann_whitney']} significant cluster associations")
    print(f"   📊 {summary['significant_bonferroni']} significant after Bonferroni correction")

def find_clustering_results():
    """Find clustering results CSV file automatically"""
    possible_paths = [
        'clustering_results.csv',
        'output/clustering_results.csv',
        'lambda_clustering_results/clustering_results.csv',
        'output/lambda_clustering_results/clustering_results.csv',
        'output/clustering_results_phase1/clustering_results.csv',
        'lambda_clustering_results/umap_embedding.csv',
        'output/lambda_clustering_results/umap_embedding.csv'
    ]
    
    for path in possible_paths:
        if Path(path).exists():
            return path
    
    return None

def find_survival_data():
    """Find survival data file automatically"""
    possible_paths = [
        'data_clinical_outcomes.xlsx',
        'data/data_clinical_outcomes.xlsx',
        'survival_data.xlsx',
        'clinical_outcomes.xlsx'
    ]
    
    for path in possible_paths:
        if Path(path).exists():
            return path
    
    return None

def main():
    parser = argparse.ArgumentParser(description="Simplified Survival and Clustering Analysis")
    parser.add_argument('--clustering-results', help='Path to clustering results CSV (auto-detected if not provided)')
    parser.add_argument('--survival-data', help='Path to survival data (auto-detected if not provided)')
    parser.add_argument('--survival-threshold', type=float, default=12, help='Survival threshold in months (default: 12)')
    parser.add_argument('--output-dir', default='survival_analysis_results', help='Output directory')
    parser.add_argument('--cluster-samples-dir', help='Path to cluster samples directory (auto-detected if not specified)')
    
    args = parser.parse_args()
    
    print("="*70)
    print("🔬 SIMPLIFIED SURVIVAL AND CLUSTERING ANALYSIS")
    print("   Focus: Good vs Bad Survival (Cancer Cases Only)")
    print("="*70)
    
    # Auto-detect clustering results if not provided
    clustering_file = args.clustering_results
    if not clustering_file:
        clustering_file = find_clustering_results()
        if not clustering_file:
            print("❌ Could not find clustering results CSV file")
            print("   Searched for: clustering_results.csv, umap_embedding.csv")
            print("   Please specify with --clustering-results")
            return
        print(f"✅ Auto-detected clustering results: {clustering_file}")
    
    # Auto-detect survival data if not provided  
    survival_file = args.survival_data
    if not survival_file:
        survival_file = find_survival_data()
        if not survival_file:
            print("❌ Could not find survival data file")
            print("   Searched for: data_clinical_outcomes.xlsx")
            print("   Please specify with --survival-data")
            return
        print(f"✅ Auto-detected survival data: {survival_file}")
    
    print(f"Clustering results: {clustering_file}")
    print(f"Survival data: {survival_file}")
    print(f"Survival threshold: {args.survival_threshold} months")
    print(f"Output directory: {args.output_dir}")
    print("="*70)
    
    # Load and prepare data
    clustering_df, survival_df, matched_cases = load_and_prepare_data(
        clustering_file, survival_file, args.survival_threshold)
    
    if clustering_df is None:
        print("❌ Failed to load and prepare data")
        return
    
    # Calculate cluster proportions
    proportions_df = calculate_cluster_proportions(clustering_df)
    
    # Perform survival-cluster analysis
    results_df, analysis_df = perform_survival_cluster_analysis(proportions_df, survival_df)
    
    # Create visualizations
    create_survival_visualizations(analysis_df, results_df, args.output_dir)
    
    # Create interactive HTML visualizations (NEW!)
    create_interactive_survival_visualizations(analysis_df, results_df, args.output_dir, args.cluster_samples_dir)
    
    # Create Kaplan-Meier curves
    create_kaplan_meier_by_clusters(analysis_df, results_df, args.output_dir)
    
    # Save results
    save_results(analysis_df, results_df, args.output_dir)
    
    print("\n" + "="*70)
    print("✅ SIMPLIFIED SURVIVAL ANALYSIS COMPLETED!")
    print("="*70)
    
    if len(results_df) > 0:
        print(f"📊 Key findings:")
        
        # Top clusters associated with good survival
        good_clusters = results_df[
            (results_df['favors'] == 'good_survival') & results_df['significant_mw']
        ]['cluster'].tolist()[:3]
        
        # Top clusters associated with bad survival
        bad_clusters = results_df[
            (results_df['favors'] == 'bad_survival') & results_df['significant_mw']
        ]['cluster'].tolist()[:3]
        
        print(f"   🟢 Clusters associated with GOOD survival: {good_clusters}")
        print(f"   🔴 Clusters associated with BAD survival: {bad_clusters}")
        
        if len(good_clusters) > 0 or len(bad_clusters) > 0:
            print(f"   ⚡ These clusters show significant survival associations!")
        else:
            print(f"   ⚠️  No significant cluster-survival associations found")
    
    print("="*70)
    print(f"📁 Results saved to: {args.output_dir}")
    print(f"🌐 Interactive HTML visualization: {args.output_dir}/interactive_survival_clusters/survival_index.html")
    print(f"📊 Statistical plots: {args.output_dir}/survival_statistical_analysis.png")
    print(f"📈 Kaplan-Meier curves: {args.output_dir}/kaplan_meier_cluster_XX.png")
    print("="*70)

if __name__ == "__main__":
    main() 