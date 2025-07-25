#!/usr/bin/env python3
"""
Interactive Survival UMAP Analysis Script
Combines global clustering UMAP visualization with survival analysis in an interactive HTML interface

Features:
    - Left panel: Interactive 2D/3D UMAP with clusters colored by survival association
    - Right panel: Updates on cluster click/hover with:
        * Kaplan-Meier survival curves
        * 50 representative cell tiles
        * Statistical metrics
    - Automatic detection of clustering results and survival data
    - Cancer-only analysis (excludes non-cancer cases)
"""

import sys
import subprocess
import os
from pathlib import Path
import json
import shutil
import warnings
warnings.filterwarnings('ignore')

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
        "plotly>=5.0.0",
        "umap-learn>=0.5.0",
        "openpyxl>=3.0.0"
    ]
    
    print("🔍 Checking dependencies...")
    
    for package in required_packages:
        package_name = package.split('>=')[0].replace('-', '_')
        if package_name == 'umap_learn':
            package_name = 'umap'
        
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
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import umap
from PIL import Image
import argparse

# Check for scipy availability
try:
    from scipy.stats import chi2_contingency, fisher_exact
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("⚠️  scipy not available, statistical tests will be skipped")

def extract_diagnostic_from_metadata(metadata):
    """Extract diagnostic category from metadata (filename, diagnostic, etc.)"""
    print(f"   🔍 Extracting diagnostic information...")
    
    if 'diagnostic_category' in metadata.columns:
        print(f"      ✅ Found 'diagnostic_category' column")
        return metadata['diagnostic_category']
    elif 'diagnostic' in metadata.columns:
        print(f"      ✅ Found 'diagnostic' column, extracting category")
        def extract_category(diagnostic):
            if pd.isna(diagnostic): return 'unknown'
            diag_str = str(diagnostic).lower()
            if diag_str.startswith('cancer'): return 'cancer'
            elif diag_str.startswith('nocancer'): return 'no_cancer'
            else: return 'unknown'
        return metadata['diagnostic'].apply(extract_category)
    elif 'tile_filename' in metadata.columns:
        print(f"      ✅ Found 'tile_filename' column, extracting from filenames")
        def extract_from_filename(filename):
            if pd.isna(filename): return 'unknown'
            filename_str = str(filename).lower()
            if any(pattern in filename_str for pattern in ['nocancer100', 'nocancer200', 'nocancer']): return 'no_cancer'
            elif any(pattern in filename_str for pattern in ['cancer100', 'cancer200', 'cancer300', 'cancer']): return 'cancer'
            else: return 'unknown'
        return metadata['tile_filename'].apply(extract_from_filename)
    else:
        print(f"      ⚠️  No diagnostic information found, checking all columns...")
        for col in metadata.columns:
            if col.lower() in ['filename', 'file_path', 'path']:
                print(f"      🔍 Trying column: {col}")
                def extract_from_path(path):
                    if pd.isna(path): return 'unknown'
                    path_str = str(path).lower()
                    if any(pattern in path_str for pattern in ['nocancer100', 'nocancer200', 'nocancer']): return 'no_cancer'
                    elif any(pattern in path_str for pattern in ['cancer100', 'cancer200', 'cancer300', 'cancer']): return 'cancer'
                    else: return 'unknown'
                diagnostic_extracted = metadata[col].apply(extract_from_path)
                if (diagnostic_extracted != 'unknown').any():
                    print(f"      ✅ Successfully extracted from {col}")
                    return diagnostic_extracted
        print(f"      ❌ No diagnostic information found")
        return pd.Series(['unknown'] * len(metadata), index=metadata.index)

def load_and_prepare_data(clustering_file, survival_file, survival_threshold_months=12, clustering_dir=None):
    """Load and prepare clustering, UMAP, and survival data"""
    print("📂 Loading global clustering results...")
    
    # Load clustering results
    clustering_df = pd.read_csv(clustering_file)
    print(f"   📊 Clustering data shape: {clustering_df.shape}")
    
    # Determine base directory for features and UMAP
    if clustering_dir:
        base_dir = Path(clustering_dir)
    else:
        base_dir = Path(clustering_file).parent
    
    # Load UMAP features if available (CORRECTED for global clustering output)
    features_path = base_dir / 'final_features.npz'
    umap_path = base_dir / 'umap_2d.csv'
    
    # Try alternative paths if not found
    if not features_path.exists():
        alt_paths = [
            base_dir / 'features.npz',
            base_dir / 'global_features.npz',
            base_dir / 'combined_features.npz',
            Path('combined_features.npz'),  # Root directory
            Path('output') / 'features' / 'combined_features.npz',
            Path('output') / 'combined_features.npz'
        ]
        for alt_path in alt_paths:
            if alt_path.exists():
                features_path = alt_path
                print(f"   📂 Found features at: {alt_path}")
                break
    
    if not umap_path.exists():
        alt_paths = [
            base_dir / 'tsne_2d.csv',        # NEW: Global clustering also produces t-SNE
            base_dir / 'umap_coordinates.csv',
            base_dir / 'umap_2d_coordinates.csv',
            base_dir / 'umap_embedding.csv',
            base_dir / 'visualizations' / 'umap_2d.csv',
            base_dir / 'visualizations' / 'tsne_2d.csv'
        ]
        for alt_path in alt_paths:
            if alt_path.exists():
                umap_path = alt_path
                print(f"   📂 Found UMAP coordinates at: {alt_path}")
                break
    
    features = None
    umap_coords = None
    
    # Debug: Show what files are available in the directory
    print(f"   🔍 Searching for files in: {base_dir}")
    if base_dir.exists():
        available_files = [f.name for f in base_dir.iterdir() if f.is_file() and (f.suffix in ['.npz', '.csv'])]
        print(f"      Available .npz/.csv files: {available_files}")
    
    if features_path.exists():
        print(f"   📂 Loading features from {features_path}")
        features_data = np.load(features_path)
        features = features_data['features']
        print(f"      ✅ Features shape: {features.shape}")
    else:
        print(f"   ⚠️  No features file found")
    
    if umap_path.exists():
        print(f"   📂 Loading UMAP coordinates from {umap_path}")
        umap_coords = pd.read_csv(umap_path)
        print(f"      ✅ UMAP coordinates shape: {umap_coords.shape}")
        print(f"      🔍 UMAP columns: {list(umap_coords.columns)}")
        
        # Standardize column names
        if umap_coords.shape[1] >= 2:
            # If columns are numeric (0, 1) or other format, rename them
            umap_coords.columns = ['umap_x', 'umap_y'] + list(umap_coords.columns[2:])
            print(f"      ✅ Renamed columns to: {list(umap_coords.columns[:2])}")
            
            # Check sample values
            print(f"      📊 Sample values:")
            print(f"         X: {umap_coords['umap_x'].head(3).tolist()}")
            print(f"         Y: {umap_coords['umap_y'].head(3).tolist()}")
        else:
            print(f"      ❌ Invalid UMAP file - need at least 2 columns")
    else:
        print(f"   ⚠️  No UMAP coordinates file found")
    
    # Extract diagnostic information
    diagnostic_categories = extract_diagnostic_from_metadata(clustering_df)
    clustering_df['diagnostic_category'] = diagnostic_categories
    
    # Display diagnostic distribution
    print(f"\n📊 Diagnostic distribution:")
    for diag, count in clustering_df['diagnostic_category'].value_counts().items():
        percentage = (count / len(clustering_df)) * 100
        print(f"   {diag}: {count:,} cells ({percentage:.1f}%)")
    
    # FILTER OUT NON-CANCERS for survival analysis
    print(f"\n🔥 FILTERING OUT NON-CANCERS for survival analysis...")
    initial_count = len(clustering_df)
    
    # Save original indices before filtering (CRITICAL for UMAP alignment)
    clustering_df['original_index'] = clustering_df.index
    
    # Normalize diagnostic categories to lowercase for consistent filtering
    clustering_df['diagnostic_normalized'] = clustering_df['diagnostic_category'].str.lower()
    
    # Handle different variations (Cancer, NoCancer, etc.)
    clustering_df['diagnostic_normalized'] = clustering_df['diagnostic_normalized'].replace({
        'cancer': 'cancer',
        'nocancer': 'no_cancer',
        'no_cancer': 'no_cancer',
        'unknown': 'unknown'
    })
    
    print(f"   🔍 Normalized diagnostic distribution:")
    for diag, count in clustering_df['diagnostic_normalized'].value_counts().items():
        percentage = (count / len(clustering_df)) * 100
        print(f"      {diag}: {count:,} cells ({percentage:.1f}%)")
    
    cancer_df = clustering_df[clustering_df['diagnostic_normalized'] == 'cancer'].copy()
    final_count = len(cancer_df)
    
    print(f"   ✅ Filtered from {initial_count:,} to {final_count:,} cancer cells")
    print(f"   ✅ Removed {initial_count - final_count:,} non-cancer cells")
    
    if final_count == 0:
        print("   ❌ No cancer cases found! Check diagnostic extraction.")
        return None, None, None, None, None
    
    # CORRECTED: Check if we have the correct cluster column
    print("\n🔍 Checking cluster column...")
    cluster_column = None
    if 'global_cluster_id' in cancer_df.columns:
        cluster_column = 'global_cluster_id'
        print(f"   ✅ Found cluster column: 'global_cluster_id'")
    elif 'cluster' in cancer_df.columns:
        cluster_column = 'cluster'
        print(f"   ✅ Found cluster column: 'cluster'")
    else:
        print(f"   ❌ No cluster column found! Available columns: {list(cancer_df.columns)}")
        return None, None, None, None, None
    
    # Extract case ID from slide names for matching
    print("\n🔗 Extracting case IDs...")
    cancer_df['case_id'] = cancer_df['slide_name'].str.extract(r'(\d+HI\d+)', expand=False)
    
    # Load survival data
    print(f"\n📂 Loading survival data from {survival_file}")
    if survival_file.endswith('.xlsx'):
        survival_df = pd.read_excel(survival_file)
    else:
        survival_df = pd.read_csv(survival_file)
    
    print(f"   📊 Survival data shape: {survival_df.shape}")
    
    # Use PATHID as case ID
    if 'PATHID' in survival_df.columns:
        survival_df['case_id'] = survival_df['PATHID']
    else:
        print("   ❌ PATHID column not found in survival data")
        return None, None, None, None, None
    
    # Clean survival data
    survival_df['death_event'] = survival_df['DEATH'].fillna(0).astype(int)
    survival_df['follow_up_months'] = survival_df['MONTHS_FU'].fillna(0)
    
    # CREATE SURVIVAL GROUPS (Good vs Bad)
    print(f"\n🎯 CREATING SURVIVAL GROUPS (threshold: {survival_threshold_months} months)...")
    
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
    clustering_cases = set(cancer_df['case_id'].dropna())
    survival_cases = set(survival_df['case_id'].dropna())
    
    matched_cases = clustering_cases.intersection(survival_cases)
    print(f"   Clustering cases: {len(clustering_cases)}")
    print(f"   Survival cases: {len(survival_cases)}")
    print(f"   Matched cases: {len(matched_cases)}")
    
    if len(matched_cases) == 0:
        print("   ❌ No matched cases found!")
        return None, None, None, None, None
    
    # Filter to matched cases only
    clustering_matched = cancer_df[cancer_df['case_id'].isin(matched_cases)].copy()
    survival_matched = survival_df[survival_df['case_id'].isin(matched_cases)].copy()
    
    print(f"   ✅ Final matched dataset: {len(clustering_matched):,} cells from {len(matched_cases)} cases")
    
    return clustering_matched, survival_matched, features, umap_coords, matched_cases, cluster_column

def calculate_cluster_proportions_and_survival(clustering_df, survival_df, cluster_column):
    """Calculate cluster proportions per case and merge with survival data"""
    print("\n📊 Calculating cluster proportions per case...")
    print(f"   🔍 Using cluster column: '{cluster_column}'")
    
    # Group by case and cluster
    cluster_counts = clustering_df.groupby(['case_id', cluster_column]).size().reset_index(name='cell_count')
    
    # Calculate total cells per case
    total_cells = clustering_df.groupby('case_id').size().reset_index(name='total_cells')
    
    # Merge and calculate proportions
    cluster_proportions = cluster_counts.merge(total_cells, on='case_id')
    cluster_proportions['proportion'] = cluster_proportions['cell_count'] / cluster_proportions['total_cells']
    
    # Pivot to get clusters as columns
    proportions_wide = cluster_proportions.pivot(index='case_id', columns=cluster_column, values='proportion').fillna(0)
    
    # Merge with survival data
    analysis_df = proportions_wide.merge(
        survival_df[['case_id', 'survival_group', 'follow_up_months', 'death_event']], 
        on='case_id'
    )
    
    # Filter out censored cases for main analysis
    analysis_df_main = analysis_df[analysis_df['survival_group'] != 'censored'].copy()
    
    print(f"   ✅ Calculated proportions for {len(proportions_wide)} cases")
    print(f"   ✅ {len(proportions_wide.columns)} clusters analyzed")
    print(f"   📊 Cases for survival analysis: {len(analysis_df_main)}")
    print(f"   📊 Good survival: {sum(analysis_df_main['survival_group'] == 'good_survival')}")
    print(f"   📊 Bad survival: {sum(analysis_df_main['survival_group'] == 'bad_survival')}")
    
    return proportions_wide, analysis_df_main

def perform_cluster_survival_analysis(analysis_df):
    """Perform survival analysis for each cluster"""
    print("\n🔬 Performing Cluster-Survival Analysis...")
    
    # Get cluster columns
    cluster_cols = [col for col in analysis_df.columns if isinstance(col, (int, float)) or str(col).isdigit()]
    
    results = []
    
    for cluster in cluster_cols:
        print(f"   🔍 Analyzing Cluster {cluster}...")
        
        # Compare cluster proportions between good and bad survival
        good_survival_props = analysis_df[analysis_df['survival_group'] == 'good_survival'][cluster]
        bad_survival_props = analysis_df[analysis_df['survival_group'] == 'bad_survival'][cluster]
        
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
            median_prop = analysis_df[cluster].median()
            analysis_df[f'{cluster}_high'] = analysis_df[cluster] > median_prop
            
            # Chi-square test
            if SCIPY_AVAILABLE:
                contingency = pd.crosstab(analysis_df['survival_group'], analysis_df[f'{cluster}_high'])
                chi2, chi2_p, dof, expected = chi2_contingency(contingency)
                
                # Effect size (Cramer's V)
                n = contingency.sum().sum()
                cramers_v = np.sqrt(chi2 / (n * (min(contingency.shape) - 1)))
            else:
                chi2, chi2_p, cramers_v = np.nan, np.nan, np.nan
            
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
                'significant_chi2': chi2_p < 0.05 if not pd.isna(chi2_p) else False,
                'favors': 'good_survival' if mean_good > mean_bad else 'bad_survival'
            })
            
            print(f"      Mann-Whitney U p = {p_value:.3f}")
            if not pd.isna(chi2_p):
                print(f"      Chi-square p = {chi2_p:.3f}")
            print(f"      Effect size (d) = {effect_size:.3f}")
            print(f"      Favors: {results[-1]['favors']}")
            
        except Exception as e:
            print(f"      ❌ Error analyzing cluster {cluster}: {e}")
            continue
    
    results_df = pd.DataFrame(results)
    
    if len(results_df) > 0:
        # Multiple testing correction
        results_df['mann_whitney_p_bonferroni'] = results_df['mann_whitney_p'] * len(results_df)
        results_df['mann_whitney_p_bonferroni'] = results_df['mann_whitney_p_bonferroni'].clip(upper=1.0)
        results_df['significant_mw_bonferroni'] = results_df['mann_whitney_p_bonferroni'] < 0.05
        
        # Sort by p-value
        results_df = results_df.sort_values('mann_whitney_p')
        
        print(f"\n   ✅ Significant Mann-Whitney associations (p < 0.05): {results_df['significant_mw'].sum()}")
        print(f"   ✅ Significant after Bonferroni correction: {results_df['significant_mw_bonferroni'].sum()}")
        
        # Print top results
        significant_results = results_df[results_df['significant_mw']].head(5)
        if len(significant_results) > 0:
            print(f"\n   🔍 Top significant clusters:")
            for _, row in significant_results.iterrows():
                direction = "↑" if row['favors'] == 'good_survival' else "↓"
                print(f"      Cluster {row['cluster']:2}: p={row['mann_whitney_p']:.2e} {direction} {row['favors']} (d={row['effect_size_d']:.2f})")
    
    return results_df

def generate_umap_if_needed(features, clustering_df, output_dir):
    """Generate UMAP coordinates if not available"""
    print("\n🗺️  Generating UMAP coordinates...")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Create UMAP
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        metric='cosine',
        random_state=42,
        verbose=True
    )
    
    # Fit and transform
    print(f"   🔄 Computing UMAP for {features.shape[0]:,} cells...")
    umap_coords = reducer.fit_transform(features)
    
    # Create DataFrame
    umap_df = pd.DataFrame({
        'umap_x': umap_coords[:, 0],
        'umap_y': umap_coords[:, 1]
    })
    
    # Save coordinates
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    umap_df.to_csv(output_path / 'umap_2d_coordinates.csv', index=False)
    
    print(f"   ✅ UMAP coordinates saved to {output_path / 'umap_2d_coordinates.csv'}")
    
    return umap_df

def create_survival_curves_for_clusters(analysis_df, results_df, output_dir):
    """Generate Kaplan-Meier survival curves for each cluster"""
    print("\n📈 Creating survival curves for clusters...")
    
    output_path = Path(output_dir)
    survival_curves_dir = output_path / 'survival_curves'
    survival_curves_dir.mkdir(parents=True, exist_ok=True)
    
    cluster_cols = [col for col in analysis_df.columns if isinstance(col, (int, float)) or str(col).isdigit()]
    survival_data = {}
    
    for cluster in cluster_cols:
        print(f"   📊 Creating survival curve for Cluster {cluster}...")
        
        # Median split
        median_prop = analysis_df[cluster].median()
        analysis_df_copy = analysis_df.copy()
        analysis_df_copy[f'cluster_{cluster}_high'] = analysis_df_copy[cluster] > median_prop
        
        # Create survival groups
        high_group = analysis_df_copy[analysis_df_copy[f'cluster_{cluster}_high']]
        low_group = analysis_df_copy[~analysis_df_copy[f'cluster_{cluster}_high']]
        
        if len(high_group) == 0 or len(low_group) == 0:
            continue
        
        try:
            # Create Kaplan-Meier plot
            plt.figure(figsize=(8, 6))
            
            # High proportion group
            kmf_high = KaplanMeierFitter()
            kmf_high.fit(high_group['follow_up_months'], high_group['death_event'], 
                         label=f'High Cluster {cluster} (n={len(high_group)})')
            kmf_high.plot_survival_function(color='red', linewidth=2)
            
            # Low proportion group
            kmf_low = KaplanMeierFitter()
            kmf_low.fit(low_group['follow_up_months'], low_group['death_event'], 
                        label=f'Low Cluster {cluster} (n={len(low_group)})')
            kmf_low.plot_survival_function(color='blue', linewidth=2)
            
            # Log-rank test
            try:
                logrank_result = logrank_test(high_group['follow_up_months'], low_group['follow_up_months'],
                                            high_group['death_event'], low_group['death_event'])
                p_value = logrank_result.p_value
            except:
                p_value = np.nan
            
            # Add statistics from results_df if available
            cluster_result = results_df[results_df['cluster'] == cluster]
            if len(cluster_result) > 0:
                mw_p = cluster_result.iloc[0]['mann_whitney_p']
                effect_size = cluster_result.iloc[0]['effect_size_d']
                title = f'Survival Curves - Cluster {cluster}\nLog-rank p={p_value:.3f}, Mann-Whitney p={mw_p:.3f}, Effect size={effect_size:.3f}'
            else:
                title = f'Survival Curves - Cluster {cluster}\nLog-rank p={p_value:.3f}'
            
            plt.title(title, fontsize=12)
            plt.xlabel('Follow-up Time (months)', fontsize=11)
            plt.ylabel('Survival Probability', fontsize=11)
            plt.legend(fontsize=10)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            # Save plot
            curve_path = survival_curves_dir / f'survival_curve_cluster_{cluster:02d}.png'
            plt.savefig(curve_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            # Store survival data for JSON
            survival_data[str(cluster)] = {
                'high_group_events': high_group['death_event'].tolist(),
                'high_group_times': high_group['follow_up_months'].tolist(),
                'low_group_events': low_group['death_event'].tolist(),
                'low_group_times': low_group['follow_up_months'].tolist(),
                'logrank_p': float(p_value) if not pd.isna(p_value) else None,
                'curve_image': f'survival_curves/survival_curve_cluster_{cluster:02d}.png'
            }
            
        except Exception as e:
            print(f"      ❌ Error creating survival curve for cluster {cluster}: {e}")
            continue
    
    # Save survival data as JSON
    with open(output_path / 'survival_data.json', 'w') as f:
        json.dump(survival_data, f, indent=2)
    
    print(f"   ✅ Survival curves saved to {survival_curves_dir}")
    return survival_data

def extract_samples_from_phase1(clustering_df, cluster_column, phase1_dir, output_dir, max_samples_per_cluster=50):
    """Extract tile samples from Phase 1 results using global cluster mapping"""
    if not phase1_dir:
        print("   ⚠️  No Phase 1 directory provided - skipping tile samples")
        return {}
    
    phase1_path = Path(phase1_dir)
    if not phase1_path.exists():
        print(f"   ⚠️  Phase 1 directory not found: {phase1_path}")
        return {}
    
    print(f"\n🎯 Extracting tile samples from Phase 1 results...")
    print(f"   📂 Phase 1 directory: {phase1_path}")
    print(f"   🔍 Using cluster column: '{cluster_column}'")
    
    # Create output directory for samples
    samples_output = Path(output_dir) / 'cluster_samples'
    samples_output.mkdir(parents=True, exist_ok=True)
    
    # Group by global cluster and collect samples
    cluster_samples_info = {}
    global_clusters = clustering_df[cluster_column].unique()
    
    print(f"   📊 Processing {len(global_clusters)} global clusters...")
    
    for global_cluster_id in sorted(global_clusters):
        print(f"      🔍 Processing global cluster {global_cluster_id}...")
        
        # Get all cells in this global cluster
        cluster_cells = clustering_df[clustering_df[cluster_column] == global_cluster_id]
        
        # Group by slide and phase1 cluster to find source locations
        slide_groups = cluster_cells.groupby(['slide_name', 'phase1_cluster_id'])
        
        collected_samples = []
        total_collected = 0
        
        for (slide_name, phase1_cluster_id), group in slide_groups:
            if total_collected >= max_samples_per_cluster:
                break
                
            # Path to Phase 1 cluster data
            cluster_dir = phase1_path / slide_name / f"cluster_{phase1_cluster_id:03d}"
            cluster_npz = cluster_dir / 'cluster_data.npz'
            
            if cluster_npz.exists():
                try:
                    # Load cluster data
                    cluster_data = np.load(cluster_npz, allow_pickle=True)
                    cluster_info_raw = cluster_data['sample_info']
                    
                    # Convert to DataFrame
                    if isinstance(cluster_info_raw, np.ndarray):
                        cluster_info = pd.DataFrame(cluster_info_raw.tolist() if cluster_info_raw.ndim > 0 else cluster_info_raw.item())
                    else:
                        cluster_info = pd.DataFrame(cluster_info_raw)
                    
                    # Sample tiles (limit per phase1 cluster to get diversity)
                    n_samples = min(10, len(cluster_info), max_samples_per_cluster - total_collected)
                    if n_samples > 0:
                        sampled = cluster_info.sample(n=n_samples, random_state=42)
                        
                        # Create destination directory
                        dest_dir = samples_output / f"cluster_{global_cluster_id:02d}"
                        dest_dir.mkdir(exist_ok=True)
                        
                        # Copy tiles if they exist
                        for idx, row in sampled.iterrows():
                            if 'tile_filename' in row and pd.notna(row['tile_filename']):
                                source_path = Path(row['tile_filename'])
                                print(f"            🔍 Checking source: {source_path}")
                                
                                if source_path.exists():
                                    dest_filename = f"global_{global_cluster_id:02d}_phase1_{slide_name}_{phase1_cluster_id:03d}_{source_path.name}"
                                    dest_path = dest_dir / dest_filename
                                    
                                    try:
                                        import shutil
                                        shutil.copy2(source_path, dest_path)
                                        collected_samples.append(f'cluster_samples/cluster_{global_cluster_id:02d}/{dest_filename}')
                                        total_collected += 1
                                        print(f"            ✅ Copied: {source_path.name} → {dest_filename}")
                                    except Exception as e:
                                        print(f"         ⚠️  Failed to copy {source_path.name}: {e}")
                                else:
                                    print(f"            ❌ Source not found: {source_path}")
                                    # Try alternative path constructions
                                    alternative_paths = [
                                        # Maybe the path is relative to phase1_dir
                                        phase1_path / row['tile_filename'],
                                        # Maybe it's just the filename in the cluster dir
                                        cluster_dir / source_path.name,
                                        # Maybe it's relative to slide dir
                                        phase1_path / slide_name / source_path.name,
                                        # Maybe the tile_filename is just relative path without extension
                                        Path(str(source_path) + '.jpg') if not source_path.suffix else source_path
                                    ]
                                    
                                    for alt_path in alternative_paths:
                                        if alt_path.exists():
                                            print(f"            🔄 Found alternative: {alt_path}")
                                            dest_filename = f"global_{global_cluster_id:02d}_phase1_{slide_name}_{phase1_cluster_id:03d}_{alt_path.name}"
                                            dest_path = dest_dir / dest_filename
                                            
                                            try:
                                                import shutil
                                                shutil.copy2(alt_path, dest_path)
                                                collected_samples.append(f'cluster_samples/cluster_{global_cluster_id:02d}/{dest_filename}')
                                                total_collected += 1
                                                print(f"            ✅ Copied (alt): {alt_path.name} → {dest_filename}")
                                                break
                                            except Exception as e:
                                                print(f"         ⚠️  Failed to copy alternative {alt_path.name}: {e}")
                                                continue
                        
                except Exception as e:
                    print(f"         ⚠️  Failed to load {cluster_npz}: {e}")
                    continue
            
        # If no samples collected, create dummy entries for testing
        if len(collected_samples) == 0:
            print(f"         ⚠️  No samples found for global cluster {global_cluster_id}, creating dummy placeholder")
            # Create a dummy placeholder to test the interface
            dummy_dir = samples_output / f"cluster_{global_cluster_id:02d}"
            dummy_dir.mkdir(exist_ok=True)
            dummy_file = dummy_dir / f"dummy_cluster_{global_cluster_id:02d}.txt"
            dummy_file.write_text(f"No images available for cluster {global_cluster_id}")
            collected_samples.append(f'cluster_samples/cluster_{global_cluster_id:02d}/dummy_cluster_{global_cluster_id:02d}.txt')
        
        cluster_samples_info[str(global_cluster_id)] = collected_samples
        print(f"         ✅ Collected {len(collected_samples)} samples for global cluster {global_cluster_id}")
    
    print(f"   ✅ Sample extraction completed!")
    total_samples = sum(len(samples) for samples in cluster_samples_info.values())
    print(f"   📊 Total samples extracted: {total_samples} across {len(cluster_samples_info)} clusters")
    
    return cluster_samples_info

def create_interactive_html_interface(clustering_df, umap_coords, results_df, analysis_df, survival_data, output_dir, cluster_column, phase1_dir=None):
    """Create the main interactive HTML interface"""
    print("\n🌐 Creating interactive HTML interface...")
    print(f"   🔍 Using cluster column: '{cluster_column}'")
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # CRITICAL: Align UMAP coordinates with clustering data
    # clustering_df has been filtered to cancer-only, but umap_coords includes all cells
    print(f"   🔍 Aligning UMAP coordinates with clustering data...")
    print(f"      Original clustering_df shape: {clustering_df.shape}")
    print(f"      UMAP coordinates shape: {umap_coords.shape}")
    
    # If there's a mismatch, we need to filter UMAP coordinates to match clustering_df
    if len(umap_coords) != len(clustering_df):
        print(f"   ⚠️  Size mismatch detected - filtering UMAP coordinates...")
        
        # Get the original indices before filtering (if available)
        if 'original_index' in clustering_df.columns:
            # Use original indices to map back to UMAP coordinates
            original_indices = clustering_df['original_index'].values
            umap_coords_filtered = umap_coords.iloc[original_indices].reset_index(drop=True)
        else:
            # Fallback: use the first N coordinates (assumes same order)
            print(f"      Using first {len(clustering_df)} UMAP coordinates (assuming same order)")
            umap_coords_filtered = umap_coords.iloc[:len(clustering_df)].reset_index(drop=True)
        
        umap_coords = umap_coords_filtered
        print(f"      Aligned UMAP coordinates shape: {umap_coords.shape}")
    
    # Reset indices to ensure alignment
    clustering_df = clustering_df.reset_index(drop=True)
    umap_coords = umap_coords.reset_index(drop=True)
    
    # Prepare UMAP data with cluster information
    umap_data = []
    
    # Group clustering data by cluster_column to get representative points
    cluster_summary = clustering_df.groupby(cluster_column).agg({
        'case_id': 'nunique',  # Number of cases
        'slide_name': 'count'  # Number of cells
    }).reset_index()
    cluster_summary.columns = ['cluster', 'n_cases', 'n_cells']
    
    # Merge with survival results
    if len(results_df) > 0:
        cluster_summary = cluster_summary.merge(
            results_df[['cluster', 'mann_whitney_p', 'effect_size_d', 'favors', 'significant_mw']], 
            on='cluster', how='left'
        )
    else:
        cluster_summary['mann_whitney_p'] = np.nan
        cluster_summary['effect_size_d'] = 0.0
        cluster_summary['favors'] = 'unknown'
        cluster_summary['significant_mw'] = False
    
    print(f"   🔄 Processing clusters for UMAP visualization...")
    print(f"   📊 Available clusters: {cluster_summary['cluster'].tolist()}")
    print(f"   📊 UMAP coordinates shape: {umap_coords.shape}")
    print(f"   📊 Clustering data shape: {clustering_df.shape}")
    
    # Sample UMAP points for each cluster
    processed_clusters = 0
    total_points_added = 0
    
    for cluster_id in cluster_summary['cluster']:
        cluster_cells = clustering_df[clustering_df[cluster_column] == cluster_id]
        
        if len(cluster_cells) == 0:
            print(f"      ⚠️ No cells found for cluster {cluster_id}")
            continue
        
        # Sample up to 1000 points per cluster for visualization
        if len(cluster_cells) > 1000:
            cluster_sample = cluster_cells.sample(n=1000, random_state=42)
        else:
            cluster_sample = cluster_cells
        
        # Get corresponding UMAP coordinates using aligned indices
        sample_indices = cluster_sample.index
        
        # Check if indices are valid
        if len(sample_indices) == 0:
            print(f"      ⚠️ No valid indices for cluster {cluster_id}")
            continue
            
        max_index = max(sample_indices)
        if max_index >= len(umap_coords):
            print(f"      ⚠️ Index out of bounds for cluster {cluster_id}: max_index={max_index}, umap_coords.shape={umap_coords.shape}")
            continue
        
        # Get UMAP coordinates for this cluster's cells
        cluster_umap = umap_coords.iloc[sample_indices]
        
        # DEBUG: Check coordinates quality for this cluster
        if processed_clusters == 0:  # Only for first cluster to avoid spam
            print(f"      🔍 First cluster ({cluster_id}) UMAP sample:")
            print(f"         Sample indices: {sample_indices[:3].tolist()}...")
            print(f"         Cluster UMAP shape: {cluster_umap.shape}")
            if len(cluster_umap) > 0:
                print(f"         Sample coordinates:")
                for i in range(min(3, len(cluster_umap))):
                    row = cluster_umap.iloc[i]
                    print(f"           Point {i}: x={row['umap_x']}, y={row['umap_y']}")
        
        # Get cluster info
        cluster_info = cluster_summary[cluster_summary['cluster'] == cluster_id].iloc[0]
        
        cluster_points = 0
        for idx, (_, umap_row) in enumerate(cluster_umap.iterrows()):
            # Validate UMAP coordinates
            x_coord = umap_row['umap_x']
            y_coord = umap_row['umap_y']
            
            # Skip invalid coordinates
            if pd.isna(x_coord) or pd.isna(y_coord) or not np.isfinite(x_coord) or not np.isfinite(y_coord):
                continue
                
            umap_data.append({
                'x': float(x_coord),
                'y': float(y_coord),
                'cluster': cluster_id,
                'n_cases': cluster_info['n_cases'],
                'n_cells': cluster_info['n_cells'],
                'p_value': cluster_info['mann_whitney_p'] if not pd.isna(cluster_info['mann_whitney_p']) else 1.0,
                'effect_size': cluster_info['effect_size_d'],
                'favors': cluster_info['favors'],
                'significant': cluster_info['significant_mw'],
                'point_id': f"{cluster_id}_{idx}"
            })
            cluster_points += 1
        
        processed_clusters += 1
        total_points_added += cluster_points
        
        if processed_clusters % 10 == 0:
            print(f"      Processed {processed_clusters} clusters, {total_points_added} points so far...")
    
    print(f"   ✅ Processed {processed_clusters} clusters, total {total_points_added} UMAP points")
    
    umap_df = pd.DataFrame(umap_data)
    
    # CRITICAL DEBUG: Check for invalid coordinates
    if len(umap_df) > 0:
        print(f"   🔍 UMAP data validation:")
        print(f"      Total points before validation: {len(umap_df)}")
        
        # Check for NaN/infinite values
        x_invalid = umap_df['x'].isna().sum() + (~np.isfinite(umap_df['x'])).sum()
        y_invalid = umap_df['y'].isna().sum() + (~np.isfinite(umap_df['y'])).sum()
        print(f"      Invalid X coordinates: {x_invalid}")
        print(f"      Invalid Y coordinates: {y_invalid}")
        
        # Show actual ranges
        if len(umap_df) > 0 and x_invalid == 0 and y_invalid == 0:
            print(f"      X range: {umap_df['x'].min():.4f} to {umap_df['x'].max():.4f}")
            print(f"      Y range: {umap_df['y'].min():.4f} to {umap_df['y'].max():.4f}")
        else:
            print(f"      ❌ All coordinates are invalid!")
            # Show sample of actual values
            print(f"      Sample X values: {umap_df['x'].head().tolist()}")
            print(f"      Sample Y values: {umap_df['y'].head().tolist()}")
    
    # DEBUG: Sample data if too many points (for testing)
    if len(umap_df) > 50000:
        print(f"   ⚠️  Large dataset detected ({len(umap_df)} points). Sampling 50k for visualization...")
        umap_df = umap_df.sample(n=50000, random_state=42).reset_index(drop=True)
        print(f"   📊 Sampled down to {len(umap_df)} points")
    
    print(f"   📊 UMAP DataFrame shape: {umap_df.shape}")
    print(f"   📊 UMAP DataFrame columns: {list(umap_df.columns)}")
    if len(umap_df) > 0:
        print(f"   📊 Sample UMAP data:")
        print(f"      X range: {umap_df['x'].min():.2f} to {umap_df['x'].max():.2f}")
        print(f"      Y range: {umap_df['y'].min():.2f} to {umap_df['y'].max():.2f}")
        print(f"      Unique clusters: {umap_df['cluster'].nunique()}")
        print(f"      Survival associations: {umap_df['favors'].value_counts().to_dict()}")
        print(f"   🔍 Color mapping verification:")
        for favor_type in ['good_survival', 'bad_survival', 'unknown']:
            count = len(umap_df[umap_df['favors'] == favor_type])
            print(f"      {favor_type}: {count:,} points")
    else:
        print(f"   ❌ UMAP DataFrame is empty!")
        return None
    
    # Calculate survival intensity for gradient coloring
    print(f"   🎨 Creating survival intensity gradient...")
    
    def calculate_survival_intensity(row):
        """Calculate survival intensity score for gradient coloring"""
        p_val = row['p_value'] if not pd.isna(row['p_value']) else 1.0
        effect_size = abs(row['effect_size']) if not pd.isna(row['effect_size']) else 0.0
        favors = row['favors']
        significant = row['significant']
        
        # Calculate intensity based on significance and effect size
        if not significant:
            return 0.0  # Neutral (gray)
        
        # -log10(p_value) for significance strength
        log_p = -np.log10(max(p_val, 1e-10))  # Avoid log(0)
        
        # Normalize effect size (cap at 3.0 for extreme values)
        norm_effect = min(effect_size, 3.0) / 3.0
        
        # Combine significance and effect size
        intensity = (log_p / 10.0 + norm_effect) / 2.0  # Scale to [0,1]
        intensity = min(intensity, 1.0)  # Cap at 1.0
        
        # Direction: positive for good survival, negative for bad survival
        if favors == 'good_survival':
            return intensity  # Positive (blue direction)
        elif favors == 'bad_survival':
            return -intensity  # Negative (red direction)
        else:
            return 0.0  # Neutral
    
    # Apply intensity calculation
    umap_df['survival_intensity'] = umap_df.apply(calculate_survival_intensity, axis=1)
    
    # Create custom colors based on intensity
    def intensity_to_color(intensity):
        """Convert survival intensity to color"""
        if intensity == 0:
            return '#808080'  # Gray for non-significant
        elif intensity > 0:
            # Blue gradient for good survival (darker = more significant)
            alpha = abs(intensity)
            blue_val = int(255 * (1 - alpha * 0.7))  # From light blue to dark blue
            return f'rgb({blue_val}, {blue_val}, 255)'
        else:
            # Red gradient for bad survival (darker = more significant)
            alpha = abs(intensity)
            red_val = int(255 * (1 - alpha * 0.7))  # From light red to dark red
            return f'rgb(255, {red_val}, {red_val})'
    
    umap_df['color'] = umap_df['survival_intensity'].apply(intensity_to_color)
    
    print(f"   📊 Intensity range: {umap_df['survival_intensity'].min():.3f} to {umap_df['survival_intensity'].max():.3f}")
    
    # Adjust color scale based on actual data range
    intensity_min = umap_df['survival_intensity'].min()
    intensity_max = umap_df['survival_intensity'].max()
    intensity_range = max(abs(intensity_min), abs(intensity_max))
    
    print(f"   🎨 Adjusting color scale: range ±{intensity_range:.3f}")
    
    # Create Plotly UMAP visualization with adjusted gradient coloring
    fig = px.scatter(
        umap_df, 
        x='x', y='y', 
        color='survival_intensity',
        color_continuous_scale=[
            [0, '#DC143C'],      # Dark red for bad survival
            [0.2, '#FF6B6B'],    # Light red
            [0.4, '#FFB6B6'],    # Very light red
            [0.5, '#D3D3D3'],    # Light gray for neutral
            [0.6, '#B6E5E5'],    # Very light blue
            [0.8, '#4ECDC4'],    # Light blue
            [1, '#008B8B']       # Dark teal for good survival
        ],
        range_color=[-intensity_range, intensity_range],  # Symmetric range
        hover_data=['cluster', 'n_cases', 'n_cells', 'p_value', 'effect_size', 'favors'],
        title="Interactive UMAP - Survival Association Intensity"
    )
    
    # BETTER APPROACH: Use different markers and sizes for significant clusters
    print(f"   ⭐ Styling significant clusters with enhanced markers...")
    
    # Import plotly.graph_objects locally to avoid scope issues
    import plotly.graph_objects as go
    
    # Prepare marker properties based on significance
    umap_df['marker_size'] = umap_df.apply(lambda row: 
        8 if row['significant'] else 3, axis=1)  # Larger for significant
    
    umap_df['marker_symbol'] = umap_df.apply(lambda row: 
        'star' if row['significant'] else 'circle', axis=1)  # Stars for significant
    
    umap_df['marker_line_width'] = umap_df.apply(lambda row: 
        2 if row['significant'] else 0, axis=1)  # Border for significant
    
    umap_df['marker_line_color'] = umap_df.apply(lambda row: 
        '#FFD700' if row['significant'] else 'rgba(0,0,0,0)', axis=1)  # Gold border for significant
    
    # Clear the figure and recreate with custom markers
    fig.data = []
    
    # Separate significant and non-significant points
    significant_mask = umap_df['significant'] == True
    non_significant = umap_df[~significant_mask]
    significant = umap_df[significant_mask]
    
    print(f"   📊 Non-significant points: {len(non_significant)}")
    print(f"   ⭐ Significant points: {len(significant)}")
    
    # Add non-significant points first (so they appear behind)
    if len(non_significant) > 0:
        fig.add_trace(go.Scatter(
            x=non_significant['x'],
            y=non_significant['y'],
            mode='markers',
            marker=dict(
                color=non_significant['survival_intensity'],
                colorscale=[
                    [0, '#DC143C'],      # Dark red for bad survival
                    [0.2, '#FF6B6B'],    # Light red
                    [0.4, '#FFB6B6'],    # Very light red
                    [0.5, '#D3D3D3'],    # Light gray for neutral
                    [0.6, '#B6E5E5'],    # Very light blue
                    [0.8, '#4ECDC4'],    # Light blue
                    [1, '#008B8B']       # Dark teal for good survival
                ],
                cmin=-intensity_range,
                cmax=intensity_range,
                size=3,
                opacity=0.6,
                line=dict(width=0),
                colorbar=dict(
                    title=dict(
                        text="Survival Association<br>Intensity",
                        side="right"
                    ),
                    tickmode="array",
                    tickvals=[-intensity_range, -intensity_range/2, 0, intensity_range/2, intensity_range],
                    ticktext=["Strong<br>Bad", "Weak<br>Bad", "Neutral", "Weak<br>Good", "Strong<br>Good"],
                    len=0.7,
                    thickness=15,
                    x=1.02
                )
            ),
            customdata=non_significant[['cluster', 'n_cases', 'n_cells', 'p_value', 'effect_size', 'favors']].values,
            hovertemplate="<b>Cluster %{customdata[0]}</b><br>" +
                         "Cases: %{customdata[1]}<br>" +
                         "Cells: %{customdata[2]}<br>" +
                         "p-value: %{customdata[3]:.3f}<br>" +
                         "Effect size: %{customdata[4]:.3f}<br>" +
                         "Association: %{customdata[5]}<br>" +
                         "<extra></extra>",
            name="Non-significant",
            showlegend=False
        ))
    
    # Add significant points with special styling
    if len(significant) > 0:
        fig.add_trace(go.Scatter(
            x=significant['x'],
            y=significant['y'],
            mode='markers',
            marker=dict(
                color=significant['survival_intensity'],
                colorscale=[
                    [0, '#DC143C'],      # Dark red for bad survival
                    [0.2, '#FF6B6B'],    # Light red
                    [0.4, '#FFB6B6'],    # Very light red
                    [0.5, '#D3D3D3'],    # Light gray for neutral
                    [0.6, '#B6E5E5'],    # Very light blue
                    [0.8, '#4ECDC4'],    # Light blue
                    [1, '#008B8B']       # Dark teal for good survival
                ],
                cmin=-intensity_range,
                cmax=intensity_range,
                symbol='star',  # Stars for significant clusters!
                size=8,  # Larger size
                opacity=0.9,
                line=dict(width=2, color='#FFD700'),  # Gold border
                colorbar=dict(
                    title=dict(
                        text="Survival Association<br>Intensity",
                        side="right"
                    ),
                    tickmode="array",
                    tickvals=[-intensity_range, -intensity_range/2, 0, intensity_range/2, intensity_range],
                    ticktext=["Strong<br>Bad", "Weak<br>Bad", "Neutral", "Weak<br>Good", "Strong<br>Good"],
                    len=0.7,
                    thickness=15,
                    x=1.02
                )
            ),
            customdata=significant[['cluster', 'n_cases', 'n_cells', 'p_value', 'effect_size', 'favors']].values,
            hovertemplate="<b>⭐ SIGNIFICANT Cluster %{customdata[0]}</b><br>" +
                         "Cases: %{customdata[1]}<br>" +
                         "Cells: %{customdata[2]}<br>" +
                         "p-value: %{customdata[3]:.3f}<br>" +
                         "Effect size: %{customdata[4]:.3f}<br>" +
                         "Association: %{customdata[5]}<br>" +
                         "<extra></extra>",
            name="Significant (p<0.05)",
            showlegend=True
        ))
        
        print(f"   ⭐ Enhanced {len(significant)} significant clusters with stars and gold borders")
    
    fig.update_layout(
        width=800,
        height=600,
        showlegend=True,  # Show legend for significant clusters
        xaxis_title="UMAP 1",
        yaxis_title="UMAP 2",
        # Optimize for large datasets
        hovermode='closest',
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="gray",
            borderwidth=1
        )
    )
    
    # Convert to regular scatter for better compatibility
    import plotly.graph_objects as go
    
    # Recreate traces as standard scatter (not scattergl)  
    new_traces = []
    for i, trace in enumerate(fig.data):
        print(f"   🔍 Converting trace {i}: {trace.name}")
        print(f"      Original x data type: {type(trace.x)}, length: {len(trace.x) if hasattr(trace.x, '__len__') else 'N/A'}")
        print(f"      Original y data type: {type(trace.y)}, length: {len(trace.y) if hasattr(trace.y, '__len__') else 'N/A'}")
        
        # Extract data properly - handle plotly's internal data format
        x_data = [float(x) for x in trace.x] if hasattr(trace.x, '__iter__') else trace.x
        y_data = [float(y) for y in trace.y] if hasattr(trace.y, '__iter__') else trace.y
        
        # Verify data
        if len(x_data) > 0 and len(y_data) > 0:
            print(f"      X sample (converted to float): {x_data[:3]}")
            print(f"      Y sample (converted to float): {y_data[:3]}")
            print(f"      X data types: {[type(x).__name__ for x in x_data[:3]]}")
            print(f"      Y data types: {[type(y).__name__ for y in y_data[:3]]}")
        
        # Extract and convert customdata properly
        customdata = None
        if hasattr(trace, 'customdata') and trace.customdata is not None:
            if hasattr(trace.customdata, '__iter__') and len(trace.customdata) > 0:
                # Convert numpy arrays to lists of native Python types
                customdata = []
                for row in trace.customdata:
                    if hasattr(row, '__iter__'):
                        converted_row = [float(x) if isinstance(x, (int, float, np.number)) else x for x in row]
                        customdata.append(converted_row)
                    else:
                        customdata.append(row)
                print(f"      Customdata sample: {customdata[0] if customdata else 'None'}")
        
        new_trace = go.Scatter(
            x=x_data,
            y=y_data,
            mode='markers',
            marker=dict(
                color=trace.marker.color,
                size=4,
                opacity=0.8,
                line=dict(width=0)
            ),
            name=trace.name,
            customdata=customdata,
            hovertemplate=trace.hovertemplate
        )
        new_traces.append(new_trace)
    
    # Create new figure with standard scatter traces
    fig = go.Figure(data=new_traces, layout=fig.layout)
    
    print(f"   🎨 Figure converted to standard scatter with {len(fig.data)} traces")
    
    # Final verification of converted figure data
    print(f"   🔍 Final figure verification:")
    for i, trace in enumerate(fig.data):
        if hasattr(trace, 'x') and hasattr(trace, 'y'):
            x_len = len(trace.x) if hasattr(trace.x, '__len__') else 0
            y_len = len(trace.y) if hasattr(trace.y, '__len__') else 0
            print(f"      Trace {i} ({trace.name}): {x_len} x-points, {y_len} y-points")
            if x_len > 0 and y_len > 0:
                x_range = f"{min(trace.x):.2f} to {max(trace.x):.2f}"
                y_range = f"{min(trace.y):.2f} to {max(trace.y):.2f}"
                print(f"         X range: {x_range}")
                print(f"         Y range: {y_range}")
    
    # Save UMAP as JSON and HTML components
    import plotly
    import json
    
    # Convert Plotly figure to JSON with proper encoding
    fig_dict = fig.to_dict()
    
    # Create the plot div and script separately for better control
    umap_div_id = 'umap-plot'
    umap_js = f"""
    console.log('Creating UMAP with data points:', {len(umap_df)});
    var plotData = {json.dumps(fig_dict)};
    console.log('Plot data:', plotData);
    Plotly.newPlot('{umap_div_id}', plotData.data, plotData.layout, {{responsive: true}});
    """
    
    # CORRECTED: Extract cluster samples from Phase 1 results
    cluster_samples_info = extract_samples_from_phase1(clustering_df, cluster_column, phase1_dir, output_dir)
    
    # Create the main HTML interface
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>🔬 Interactive Survival UMAP Analysis</title>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 0;
                padding: 0;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
            }}
            
            .header {{
                text-align: center;
                padding: 15px;
                color: white;
                background: rgba(0,0,0,0.1);
            }}
            
            .header h1 {{
                margin: 0;
                font-size: 24px;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
            }}
            
            .legend-info {{
                background: rgba(255,255,255,0.95);
                padding: 10px;
                border-radius: 8px;
                margin: 10px 0;
                font-size: 12px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            }}
            
            .color-legend {{
                display: flex;
                align-items: center;
                margin: 5px 0;
            }}
            
            .color-dot {{
                width: 12px;
                height: 12px;
                border-radius: 50%;
                margin-right: 8px;
            }}
            
            .container {{
                display: grid;
                grid-template-columns: 1fr 400px;
                gap: 15px;
                padding: 15px;
                max-width: 1400px;
                margin: 0 auto;
                min-height: calc(100vh - 80px);
            }}
            
            .left-panel {{
                background: white;
                border-radius: 10px;
                padding: 15px;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                overflow: hidden;
            }}
            
            #umap-container {{
                width: 100%;
                height: calc(100vh - 110px);
                min-height: 500px;
            }}
            
            .right-panel {{
                background: white;
                border-radius: 10px;
                padding: 15px;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                overflow-y: auto;
                max-height: calc(100vh - 110px);
            }}
            
            .cluster-info {{
                text-align: center;
                padding: 20px;
                color: #666;
                border: 2px dashed #ddd;
                border-radius: 8px;
                margin-bottom: 15px;
            }}
            
            .cluster-header {{
                background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
                color: white;
                padding: 12px;
                border-radius: 8px;
                margin-bottom: 15px;
                text-align: center;
            }}
            
            .cluster-header.bad-survival {{
                background: linear-gradient(135deg, #dc3545 0%, #fd7e14 100%);
            }}
            
            .survival-curve {{
                width: 100%;
                max-width: 100%;
                border-radius: 8px;
                margin-bottom: 15px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            }}
            
            .metrics-grid {{
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 8px;
                margin-bottom: 15px;
            }}
            
            .metric-card {{
                background: #f8f9fa;
                padding: 8px;
                border-radius: 6px;
                text-align: center;
                border-left: 3px solid #007bff;
            }}
            
            .metric-card.significant {{
                border-left-color: #28a745;
                background: #e8f5e8;
            }}
            
            .metric-value {{
                font-size: 14px;
                font-weight: bold;
                color: #333;
            }}
            
            .metric-label {{
                font-size: 11px;
                color: #666;
                margin-top: 3px;
            }}
            
            .samples-container {{
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(60px, 1fr));
                gap: 4px;
                margin-top: 10px;
            }}
            
            .sample-tile {{
                background: #f8f9fa;
                border-radius: 4px;
                overflow: hidden;
                box-shadow: 0 1px 3px rgba(0,0,0,0.1);
                transition: transform 0.2s;
            }}
            
            .sample-tile:hover {{
                transform: scale(1.05);
            }}
            
            .sample-tile img {{
                width: 100%;
                height: 60px;
                object-fit: cover;
                display: block;
            }}
            
            .loading {{
                text-align: center;
                padding: 20px;
                color: #666;
            }}
            
            @media (max-width: 1200px) {{
                .container {{
                    grid-template-columns: 1fr;
                    grid-template-rows: auto auto;
                }}
                
                .left-panel {{
                    height: 500px;
                }}
            }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🔬 Interactive Survival UMAP Analysis</h1>
            <p>Gradient heatmap showing survival association intensity • Click clusters to explore curves and samples</p>
        </div>
        
        <div class="container">
            <div class="left-panel">
                <div class="legend-info">
                    <h4 style="margin: 0 0 8px 0;">🎨 Color Legend</h4>
                    <div class="color-legend">
                        <div class="color-dot" style="background: #FF6B6B;"></div>
                        <span><strong>Red:</strong> Associated with bad survival (darker = stronger)</span>
                    </div>
                    <div class="color-legend">
                        <div class="color-dot" style="background: #4ECDC4;"></div>
                        <span><strong>Blue:</strong> Associated with good survival (darker = stronger)</span>
                    </div>
                    <div class="color-legend">
                        <div class="color-dot" style="background: #808080;"></div>
                        <span><strong>Gray:</strong> No significant survival association</span>
                    </div>
                    <div style="margin-top: 8px; font-style: italic;">
                        ⭐ <strong>Significant clusters:</strong> Shown as gold-bordered stars (p < 0.05)
                    </div>
                </div>
                <div id="umap-container">
                    <div id="{umap_div_id}" style="width:100%; height:calc(100% - 120px);"></div>
                </div>
            </div>
            
            <div class="right-panel">
                <div id="cluster-details">
                    <div class="cluster-info">
                        <h3>🎯 Cluster Explorer</h3>
                        <p>Click on a cluster in the UMAP to view:</p>
                        <ul style="text-align: left; display: inline-block;">
                            <li>📈 Kaplan-Meier survival curve</li>
                            <li>📊 Statistical metrics</li>
                            <li>🔬 50 representative cell samples</li>
                        </ul>
                    </div>
                </div>
            </div>
        </div>
        
        <script>
            // Survival data and cluster samples
            const survivalData = {json.dumps(survival_data, indent=2)};
            const clusterSamples = {json.dumps(cluster_samples_info, indent=2)};
            const clusterResults = {results_df.to_json(orient='records') if len(results_df) > 0 else '[]'};
            
            // Initialize UMAP plot when Plotly is ready
            function initializeUMAP() {{
                if (typeof Plotly !== 'undefined') {{
                    console.log('Plotly loaded, creating UMAP plot...');
                    try {{
                        {umap_js}
                        console.log('UMAP plot created successfully');
                        
                        // Debug: Check plot data and force appropriate zoom
                        const plotDiv = document.getElementById('{umap_div_id}');
                        if (plotDiv && plotDiv.data) {{
                            console.log('Plot traces:', plotDiv.data.length);
                            let allX = [], allY = [];
                            for (let i = 0; i < plotDiv.data.length; i++) {{
                                const trace = plotDiv.data[i];
                                if (trace.x && trace.x.length > 0) {{
                                    allX = allX.concat(Array.from(trace.x));
                                    allY = allY.concat(Array.from(trace.y));
                                    console.log(trace.name + ':', trace.x.length, 'points');
                                }}
                            }}
                            
                            const xRange = [Math.min(...allX), Math.max(...allX)];
                            const yRange = [Math.min(...allY), Math.max(...allY)];
                            console.log('X range:', xRange[0].toFixed(2), 'to', xRange[1].toFixed(2));
                            console.log('Y range:', yRange[0].toFixed(2), 'to', yRange[1].toFixed(2));
                            
                            // Force autoscale to fit all data
                            Plotly.relayout('{umap_div_id}', {{
                                'xaxis.autorange': true,
                                'yaxis.autorange': true
                            }});
                            
                            // Check if points are actually rendered
                            setTimeout(() => {{
                                const umapDiv = document.getElementById('{umap_div_id}');
                                const plotlyPlot = umapDiv && umapDiv._fullLayout;
                                if (plotlyPlot) {{
                                    console.log('Final layout xaxis range:', plotlyPlot.xaxis.range);
                                    console.log('Final layout yaxis range:', plotlyPlot.yaxis.range);
                                    
                                    // Check for visible markers
                                    const markers = umapDiv.querySelectorAll('.scatterlayer .scatter .point');
                                    console.log('Visible marker elements:', markers.length);
                                }}
                            }}, 1000);
                        }}
                        
                        setupEventListeners();
                    }} catch (error) {{
                        console.error('Error creating UMAP plot:', error);
                        document.getElementById('{umap_div_id}').innerHTML = '<p>Error loading UMAP plot. Check console for details.</p>';
                    }}
                }} else {{
                    console.log('Waiting for Plotly to load...');
                    setTimeout(initializeUMAP, 100);
                }}
            }}
            
            // Global function to load cluster details (must be outside setupEventListeners for scope)
            function loadClusterDetails(clusterId) {{
                console.log('loadClusterDetails called with:', clusterId, typeof clusterId);
                
                const detailsDiv = document.getElementById('cluster-details');
                detailsDiv.innerHTML = '<div class="loading">🔄 Loading cluster ' + clusterId + ' details...</div>';
                
                // Find cluster results
                const clusterResult = clusterResults.find(r => r.cluster == clusterId);
                console.log('Found cluster result:', clusterResult);
                
                if (!clusterResult) {{
                    // Try with type conversion
                    const clusterResultNum = clusterResults.find(r => r.cluster == Number(clusterId));
                    const clusterResultStr = clusterResults.find(r => r.cluster == String(clusterId));
                    console.log('Trying number conversion:', clusterResultNum);
                    console.log('Trying string conversion:', clusterResultStr);
                    
                    if (clusterResultNum) {{
                        clusterResult = clusterResultNum;
                    }} else if (clusterResultStr) {{
                        clusterResult = clusterResultStr;
                    }}
                }}
                
                const finalClusterResult = clusterResult;
                
                // Build the details HTML
                let html = '';
                
                // Header
                const survivalType = finalClusterResult ? finalClusterResult.favors : 'unknown';
                const isSignificant = finalClusterResult ? finalClusterResult.significant_mw : false;
                const headerClass = survivalType === 'good_survival' ? '' : 'bad-survival';
                
                html += `<div class="cluster-header ${{headerClass}}">`;
                html += `<h3>🔬 Cluster ${{clusterId.toString().padStart(2, '0')}}</h3>`;
                html += `<p>${{survivalType.replace('_', ' ').toUpperCase()}} Associated</p>`;
                if (isSignificant) {{
                    html += '<p>⭐ STATISTICALLY SIGNIFICANT</p>';
                }}
                html += '</div>';
                
                // Survival curve
                const clusterKey = String(clusterId);  // Ensure string key for data lookup
                console.log('Looking for survival data with key:', clusterKey);
                console.log('Available survival keys:', Object.keys(survivalData));
                
                if (survivalData[clusterKey] && survivalData[clusterKey].curve_image) {{
                    html += `<img src="${{survivalData[clusterKey].curve_image}}" class="survival-curve" alt="Survival curve for cluster ${{clusterId}}">`;
                }}
                
                // Metrics
                if (finalClusterResult) {{
                    html += '<div class="metrics-grid">';
                    
                    const significantClass = isSignificant ? 'significant' : '';
                    
                    html += `<div class="metric-card ${{significantClass}}">`;
                    html += `<div class="metric-value">${{finalClusterResult.mann_whitney_p.toExponential(2)}}</div>`;
                    html += '<div class="metric-label">Mann-Whitney p</div>';
                    html += '</div>';
                    
                    html += `<div class="metric-card">`;
                    html += `<div class="metric-value">${{finalClusterResult.effect_size_d.toFixed(3)}}</div>`;
                    html += '<div class="metric-label">Effect Size</div>';
                    html += '</div>';
                    
                    html += `<div class="metric-card">`;
                    html += `<div class="metric-value">${{finalClusterResult.good_survival_mean.toFixed(3)}}</div>`;
                    html += '<div class="metric-label">Good Survival</div>';
                    html += '</div>';
                    
                    html += `<div class="metric-card">`;
                    html += `<div class="metric-value">${{finalClusterResult.bad_survival_mean.toFixed(3)}}</div>`;
                    html += '<div class="metric-label">Bad Survival</div>';
                    html += '</div>';
                    
                    html += '</div>';
                }}
                
                // Sample tiles
                console.log('Looking for cluster samples with key:', clusterKey);
                console.log('Available sample keys:', Object.keys(clusterSamples));
                
                if (clusterSamples[clusterKey]) {{
                    console.log('Found samples for cluster:', clusterKey, 'Count:', clusterSamples[clusterKey].length);
                    console.log('Sample paths:', clusterSamples[clusterKey]);
                    html += '<h4>🔬 Representative Cell Samples</h4>';
                    html += '<div class="samples-container">';
                    
                    clusterSamples[clusterKey].forEach((imagePath, index) => {{
                        html += `<div class="sample-tile">`;
                        if (imagePath.endsWith('.txt')) {{
                            // Handle dummy placeholders
                            html += `<div style="padding: 10px; text-align: center; background: #f0f0f0; border-radius: 4px;">No images available</div>`;
                        }} else {{
                            html += `<img src="${{imagePath}}" alt="Sample ${{index + 1}}" loading="lazy" 
                                       onerror="this.style.display='none'; this.nextSibling.style.display='block';">`;
                            html += `<div style="display:none; padding: 10px; text-align: center; background: #ffebee; border-radius: 4px; font-size: 11px;">Image not found<br/>${{imagePath}}</div>`;
                        }}
                        html += '</div>';
                    }});
                    
                    html += '</div>';
                }} else {{
                    html += '<p style="text-align: center; color: #666; margin-top: 15px;">No sample images available for this cluster</p>';
                }}
                
                detailsDiv.innerHTML = html;
            }}
            
            function setupEventListeners() {{
                // Get the plotly div after it's created
                const plotDiv = document.getElementById('{umap_div_id}');
            
                // Add click event listener
                if (plotDiv) {{
                    plotDiv.on('plotly_click', function(data) {{
                        const point = data.points[0];
                        const clusterId = point.customdata[0];
                        
                        console.log('Clicked point:', point);
                        console.log('Cluster ID:', clusterId, 'Type:', typeof clusterId);
                        console.log('Available cluster results:', clusterResults.map(r => r.cluster));
                        
                        loadClusterDetails(clusterId);
                    }});
                    
                    plotDiv.on('plotly_hover', function(data) {{
                        const point = data.points[0];
                        // Optional: could add hover effects here
                    }});
                }}
            }} // End of setupEventListeners function
            
            // Load first significant cluster by default
            function loadFirstCluster() {{
                const significantCluster = clusterResults.find(r => r.significant_mw);
                if (significantCluster) {{
                    loadClusterDetails(significantCluster.cluster);
                }}
            }}
            
            // Initialize everything when page loads
            initializeUMAP();
            setTimeout(loadFirstCluster, 1500);
        </script>
    </body>
    </html>
    """
    
    # Save the main HTML file
    with open(output_path / 'interactive_survival_umap.html', 'w') as f:
        f.write(html_content)
    
    print(f"   ✅ Interactive HTML interface created: {output_path / 'interactive_survival_umap.html'}")
    
    return output_path / 'interactive_survival_umap.html'

def save_results(clustering_df, analysis_df, results_df, survival_data, output_dir, cluster_column):
    """Save all analysis results"""
    print("\n💾 Saving results...")
    print(f"   🔍 Using cluster column: '{cluster_column}'")
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Save analysis results
    if len(results_df) > 0:
        results_df.to_csv(output_path / 'cluster_survival_analysis_results.csv', index=False)
    
    # Save analysis dataset  
    analysis_df.to_csv(output_path / 'survival_analysis_dataset.csv', index=False)
    
    # Save clustering data with survival info
    clustering_df.to_csv(output_path / 'clustering_data_with_survival.csv', index=False)
    
    # Create summary report
    summary = {
        'analysis_date': pd.Timestamp.now().isoformat(),
        'cluster_column_used': cluster_column,
        'total_cancer_cells': len(clustering_df),
        'total_cases': len(analysis_df),
        'good_survival_cases': int(sum(analysis_df['survival_group'] == 'good_survival')),
        'bad_survival_cases': int(sum(analysis_df['survival_group'] == 'bad_survival')),
        'total_clusters': len([col for col in analysis_df.columns if isinstance(col, (int, float)) or str(col).isdigit()]),
        'significant_clusters': int(results_df['significant_mw'].sum()) if len(results_df) > 0 else 0,
        'significant_bonferroni': int(results_df['significant_mw_bonferroni'].sum()) if len(results_df) > 0 else 0,
        'clusters_good_survival': results_df[results_df['favors'] == 'good_survival']['cluster'].tolist() if len(results_df) > 0 else [],
        'clusters_bad_survival': results_df[results_df['favors'] == 'bad_survival']['cluster'].tolist() if len(results_df) > 0 else [],
        'survival_curves_generated': len(survival_data)
    }
    
    with open(output_path / 'analysis_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"   ✅ Results saved to {output_path}")
    print(f"   📊 {summary['significant_clusters']} significant cluster-survival associations")

def find_clustering_results(clustering_dir=None):
    """Find clustering results automatically or in specified directory"""
    if clustering_dir:
        # Look in specified directory
        clustering_path = Path(clustering_dir)
        # CORRECTED: Use the actual filename from global clustering
        file_path = clustering_path / 'final_clusters.csv'
        if file_path.exists():
            return str(file_path)
        
        # If no direct file found, check subdirectories
        for subdir in clustering_path.iterdir():
            if subdir.is_dir():
                file_path = subdir / 'final_clusters.csv'
                if file_path.exists():
                    return str(file_path)
        
        return None
    
    # Auto-detect (search for real global clustering output files)
    possible_paths = [
        'output/phase2_results/final_clusters.csv',           # NEW: Standard hierarchical output
        'global_clustering_results/final_clusters.csv',      # NEW: Direct global clustering
        'output/global_clustering_results/final_clusters.csv',
        'phase2_results/final_clusters.csv',                 # NEW: Phase 2 output
        'output/global_clustering_GPU_fixed/final_clusters.csv', 
        'output/global_clustering_results/clustering_results.csv',  # Fallback
        'clustering_results.csv',
        'final_clusters.csv'
    ]
    
    for path in possible_paths:
        if Path(path).exists():
            return path
    
    return None

def find_survival_data():
    """Find survival data automatically"""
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
    parser = argparse.ArgumentParser(description="Interactive Survival UMAP Analysis")
    parser.add_argument('--clustering-dir', help='Path to clustering results directory (contains final_clusters.csv, features, UMAP)')
    parser.add_argument('--clustering-results', help='Path to clustering results CSV (auto-detected if not provided)')
    parser.add_argument('--survival-data', help='Path to survival data (auto-detected if not provided)')
    parser.add_argument('--survival-threshold', type=float, default=12, help='Survival threshold in months (default: 12)')
    parser.add_argument('--output-dir', default='interactive_survival_analysis', help='Output directory')
    parser.add_argument('--phase1-dir', help='Path to Phase 1 per-slide clustering results (e.g., ./output/KNN_perslide) for tile samples extraction')
    
    args = parser.parse_args()
    
    print("="*80)
    print("🔬 INTERACTIVE SURVIVAL UMAP ANALYSIS")
    print("   Combines: Global Clustering + UMAP + Survival Analysis + Interactive Interface")
    print("="*80)
    
    # Auto-detect clustering results
    clustering_file = args.clustering_results
    if not clustering_file:
        clustering_file = find_clustering_results(args.clustering_dir)
        if not clustering_file:
            print("❌ Could not find clustering results CSV file")
            if args.clustering_dir:
                print(f"   Searched in: {args.clustering_dir}")
            else:
                print("   Searched for: final_clusters.csv in output directories")
            print("   Please specify with --clustering-results or --clustering-dir")
            return
        print(f"✅ Auto-detected clustering results: {clustering_file}")
    
    # Validate clustering directory if specified
    if args.clustering_dir and not Path(args.clustering_dir).exists():
        print(f"❌ Clustering directory does not exist: {args.clustering_dir}")
        return
    
    # Auto-detect survival data
    survival_file = args.survival_data
    if not survival_file:
        survival_file = find_survival_data()
        if not survival_file:
            print("❌ Could not find survival data file")
            print("   Searched for: data_clinical_outcomes.xlsx")
            print("   Please specify with --survival-data")
            return
        print(f"✅ Auto-detected survival data: {survival_file}")
    
    # CORRECTED: Auto-detect Phase 1 results for tile samples
    phase1_dir = args.phase1_dir
    if not phase1_dir:
        possible_dirs = []
        
        # If clustering_dir is specified, look for phase1_dir
        if args.clustering_dir:
            base_dir = Path(args.clustering_dir)
            possible_dirs.extend([
                str(base_dir.parent / 'phase1_results'),  # phase2_results -> phase1_results
                str(base_dir / '../phase1_results'),
                str(base_dir / 'phase1_results')
            ])
        
        # Add default search paths for Phase 1
        possible_dirs.extend([
            'output/KNN_perslide',                     # NEW: Actual Phase 1 location
            'output/phase1_results',
            'phase1_results', 
            'output/hierarchical_results/phase1_results',
            'output/per_slide_results',                # Alternative name
            '../phase1_results',
            './KNN_perslide',                         # Direct path variation
            'KNN_perslide'
        ])
        
        for dir_path in possible_dirs:
            if Path(dir_path).exists():
                phase1_dir = dir_path
                break
    
    if phase1_dir:
        print(f"✅ Auto-detected Phase 1 results for tile samples: {phase1_dir}")
    else:
        print("⚠️  No Phase 1 results directory found - samples will be skipped")
        print("   💡 To specify manually, use: --phase1-dir ./output/KNN_perslide")
    
    print(f"Clustering directory: {args.clustering_dir or 'Auto-detected'}")
    print(f"Clustering results: {clustering_file}")
    print(f"Survival data: {survival_file}")
    print(f"Survival threshold: {args.survival_threshold} months")
    print(f"Output directory: {args.output_dir}")
    print(f"Phase 1 results: {phase1_dir or 'None'}")
    print("="*80)
    
    # Step 1: Load and prepare data
    clustering_df, survival_df, features, umap_coords, matched_cases, cluster_column = load_and_prepare_data(
        clustering_file, survival_file, args.survival_threshold, args.clustering_dir)
    
    if clustering_df is None:
        print("❌ Failed to load and prepare data")
        return
    
    # Step 2: Generate UMAP if needed
    if umap_coords is None:
        if features is not None:
            umap_coords = generate_umap_if_needed(features, clustering_df, args.output_dir)
        else:
            print("❌ No UMAP coordinates or features available")
            print("\n🔧 To fix this issue:")
            print("   1. Provide features file (combined_features.npz) in:")
            print(f"      - {args.clustering_dir}/")
            print("      - ./combined_features.npz")
            print("      - ./output/combined_features.npz")
            print("   2. OR provide pre-computed UMAP coordinates (umap_2d.csv) in:")
            print(f"      - {args.clustering_dir}/")
            print("   3. Features file should contain 'features' array with shape (n_cells, n_features)")
            print("   4. UMAP file should contain 'umap_x' and 'umap_y' columns")
            return
    
    # Step 3: Calculate cluster proportions and merge with survival
    proportions_df, analysis_df = calculate_cluster_proportions_and_survival(clustering_df, survival_df, cluster_column)
    
    # Step 4: Perform survival analysis
    results_df = perform_cluster_survival_analysis(analysis_df)
    
    # Step 5: Create survival curves
    survival_data = create_survival_curves_for_clusters(analysis_df, results_df, args.output_dir)
    
    # Step 6: Create interactive HTML interface
    html_file = create_interactive_html_interface(
        clustering_df, umap_coords, results_df, analysis_df, survival_data, 
        args.output_dir, cluster_column, phase1_dir
    )
    
    # Step 7: Save results
    save_results(clustering_df, analysis_df, results_df, survival_data, args.output_dir, cluster_column)
    
    print("\n" + "="*80)
    print("✅ INTERACTIVE SURVIVAL UMAP ANALYSIS COMPLETED!")
    print("="*80)
    
    if len(results_df) > 0:
        print(f"📊 Key findings:")
        
        # Significant clusters
        significant_clusters = results_df[results_df['significant_mw']]
        
        if len(significant_clusters) > 0:
            print(f"   ⭐ {len(significant_clusters)} clusters with significant survival associations:")
            
            for _, row in significant_clusters.head(5).iterrows():
                direction = "🟢" if row['favors'] == 'good_survival' else "🔴"
                print(f"      {direction} Cluster {row['cluster']:2}: {row['favors'].replace('_', ' ')} (p={row['mann_whitney_p']:.2e}, d={row['effect_size_d']:.3f})")
        else:
            print(f"   ⚠️  No significant cluster-survival associations found")
    
    print("="*80)
    print(f"🌐 Interactive Interface: {html_file}")
    print(f"📁 All Results: {args.output_dir}")
    print(f"📊 Statistical Results: {args.output_dir}/cluster_survival_analysis_results.csv")
    print(f"📈 Survival Curves: {args.output_dir}/survival_curves/")
    print("="*80)
    print("🎯 Open the HTML file in your browser to explore clusters interactively!")
    print("="*80)

if __name__ == "__main__":
    main() 