#!/usr/bin/env python3
"""
Diagnosis Statistics Analysis

Performs comprehensive statistical analysis of cluster-diagnosis associations using global clustering results.
Includes both univariate and multivariate analysis with enhanced visualizations.
Automatically creates survival data Excel file combining clinical outcomes with cluster proportions.

Usage:
    # Univariate analysis only
    python 08_diagnosis_stats.py \
        --clustering-results global_clustering_results/final_clusters.csv \
        --output-dir diagnosis_stats_results \
        --univariate
    
    # Multivariate analysis only (clusters >1000 tiles)
    python 08_diagnosis_stats.py \
        --clustering-results global_clustering_results/final_clusters.csv \
        --output-dir diagnosis_stats_results \
        --multivariate
    
    # Both analyses with custom clinical file
    python 08_diagnosis_stats.py \
        --clustering-results global_clustering_results/final_clusters.csv \
        --output-dir diagnosis_stats_results \
        --univariate --multivariate \
        --clinical-file path/to/clinical_data.xlsx
    
    # Analysis on projected tiles (from script 09)
    python 08_diagnosis_stats.py \
        --clustering-results tile_projection_results/projected_tiles.csv \
        --output-dir diagnosis_stats_projected \
        --univariate --multivariate
    
    # Monte Carlo Cross-Validation with Optuna optimization (150 trials)
    python 08_diagnosis_stats.py \
        --clustering-results global_clustering_results/final_clusters.csv \
        --output-dir diagnosis_stats_monte_carlo_optuna \
        --multivariate --optuna-trials 150
    
    # Quick Monte Carlo with fewer trials (60 trials)
    python 08_diagnosis_stats.py \
        --clustering-results global_clustering_results/final_clusters.csv \
        --output-dir diagnosis_stats_quick \
        --multivariate --optuna-trials 60
"""

import numpy as np
import pandas as pd
import sys
import time
import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import traceback
from collections import defaultdict
warnings.filterwarnings("ignore")

# Excel file handling
try:
    import openpyxl
    EXCEL_AVAILABLE = True
except ImportError:
    EXCEL_AVAILABLE = False
    print("Warning: openpyxl not available - Excel file creation will be skipped")
    print("Install with: pip install openpyxl")

# Statistical analysis
try:
    from scipy.stats import fisher_exact, chi2_contingency
    from statsmodels.stats.multitest import multipletests
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("Error: scipy and statsmodels required")
    print("Install with: pip install scipy statsmodels")
    sys.exit(1)

# Machine learning for multivariate analysis
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, classification_report
    from sklearn.preprocessing import StandardScaler
    import joblib
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available - multivariate analysis will be limited")

# SHAP and XGBoost for interpretable ML analysis
try:
    import shap
    import xgboost
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("Warning: shap and xgboost not available - SHAP analysis will be skipped")
    print("Install with: pip install shap xgboost")

# Optuna for hyperparameter optimization
try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    print("Warning: optuna not available - hyperparameter optimization will be skipped")
    print("Install with: pip install optuna")

# GPU data preparation with cuDF
try:
    import cudf
    CUDF_AVAILABLE = True
except ImportError:
    CUDF_AVAILABLE = False
    print("Info: cuDF not available - data preparation will use CPU")
    print("Install with: conda install -c conda-forge cudf")

# GPU detection and optimization
def check_gpu_availability():
    """Check GPU availability and XGBoost GPU support"""
    gpu_info = {
        'cuda_available': False,
        'xgboost_gpu_support': False,
        'gpu_memory': None,
        'gpu_name': None
    }
    
    # Check CUDA availability
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            gpu_info['cuda_available'] = True
            # Extract GPU info from nvidia-smi output
            lines = result.stdout.split('\n')
            for line in lines:
                if 'GeForce' in line or 'Quadro' in line or 'Tesla' in line or 'RTX' in line or 'GTX' in line:
                    gpu_info['gpu_name'] = line.split('|')[1].strip() if '|' in line else line.strip()
                if 'MiB' in line and 'Memory' in line:
                    gpu_info['gpu_memory'] = line.split('|')[2].strip() if '|' in line else line.strip()
    except Exception as e:
        print(f"CUDA check failed: {e}")
    
    # Check XGBoost GPU support
    if SHAP_AVAILABLE:
        try:
            # Try to create a small XGBoost model with GPU (modern syntax)
            test_model = xgboost.XGBClassifier(tree_method='hist', device='cuda', n_estimators=1, random_state=42)
            # Create minimal test data
            import numpy as np
            X_test = np.random.rand(10, 5)
            y_test = np.random.randint(0, 2, 10)
            test_model.fit(X_test, y_test)
            gpu_info['xgboost_gpu_support'] = True
        except Exception as e:
            gpu_info['xgboost_gpu_support'] = False
    
    return gpu_info

def print_gpu_status():
    """Print comprehensive GPU status"""
    print("\n" + "="*60)
    print("GPU ACCELERATION STATUS")
    print("="*60)
    
    gpu_info = check_gpu_availability()
    
    if gpu_info['cuda_available']:
        print(f"NVIDIA GPU detected: {gpu_info['gpu_name']}")
        print(f"GPU Memory: {gpu_info['gpu_memory']}")
    else:
        print("No NVIDIA GPU detected or nvidia-smi not available")
    
    if gpu_info['xgboost_gpu_support']:
        print("XGBoost GPU acceleration available")
        print("Performance boost: 10x-50x faster training expected")
    else:
        print("XGBoost GPU acceleration not available")
        print("To enable GPU acceleration:")
        print("  conda install -c conda-forge py-xgboost-gpu")
        print("  OR")
        print("  pip uninstall xgboost && pip install xgboost")
    
    # Check cuDF availability
    if CUDF_AVAILABLE:
        print("cuDF available - GPU data preparation enabled")
        print("End-to-end GPU pipeline: data prep + training")
    else:
        print("cuDF not available - data preparation on CPU")
        print("To enable GPU data preparation:")
        print("  conda install -c conda-forge cudf")
    
    print("="*60)
    return gpu_info

def extract_diagnostic_from_metadata(metadata):
    """Extract diagnostic category from metadata"""
    
    # First try 'diagnostic' column as it's the primary source
    if 'diagnostic' in metadata.columns:
        def extract_category(diagnostic):
            if pd.isna(diagnostic):
                return 'unknown'
            diag_str = str(diagnostic).lower()
            if 'cancer' in diag_str:
                if any(pattern in diag_str for pattern in ['nocancer', 'no_cancer', 'no-cancer']):
                    return 'no_cancer'
                else:
                    return 'cancer'
            else:
                return 'unknown'
        return metadata['diagnostic'].apply(extract_category)
    
    # Fallback to diagnostic_category
    elif 'diagnostic_category' in metadata.columns:
        def extract_category(diagnostic):
            if pd.isna(diagnostic):
                return 'unknown'
            diag_str = str(diagnostic).lower()
            if 'cancer' in diag_str:
                if any(pattern in diag_str for pattern in ['nocancer', 'no_cancer', 'no-cancer']):
                    return 'no_cancer'
                else:
                    return 'cancer'
            else:
                return 'unknown'
        return metadata['diagnostic_category'].apply(extract_category)
    
    else:
        return pd.Series(['unknown'] * len(metadata), index=metadata.index)

def load_clustering_results(clustering_file):
    """Load global clustering results"""
    print(f"Loading clustering results from: {clustering_file}")
    
    clustering_path = Path(clustering_file)
    if not clustering_path.exists():
        print(f"Error: Clustering results file not found: {clustering_file}")
        sys.exit(1)
    
    # Load main results
    df = pd.read_csv(clustering_path)
    
    # Handle different column names for cluster ID
    cluster_id_col = None
    if 'global_cluster_id' in df.columns:
        cluster_id_col = 'global_cluster_id'
    elif 'projected_global_cluster_id' in df.columns:
        cluster_id_col = 'projected_global_cluster_id'
        # Add compatibility column
        df['global_cluster_id'] = df['projected_global_cluster_id']
    else:
        print("Error: No cluster ID column found. Expected 'global_cluster_id' or 'projected_global_cluster_id'")
        print(f"Available columns: {list(df.columns)}")
        sys.exit(1)
    
    print(f"Loaded: {len(df):,} tiles with {df['global_cluster_id'].nunique()} clusters")
    
    # Extract diagnostic categories
    diagnostic_categories = extract_diagnostic_from_metadata(df)
    df['diagnostic_category'] = diagnostic_categories
    
    # Filter out unknown diagnostics
    valid_mask = df['diagnostic_category'] != 'unknown'
    df_filtered = df[valid_mask].copy()
    
    print(f"Diagnostic distribution:")
    for diag, count in df_filtered['diagnostic_category'].value_counts().items():
        percentage = (count / len(df_filtered)) * 100
        print(f"  • {diag}: {count:,} tiles ({percentage:.1f}%)")
    
    print(f"Analysis dataset: {len(df_filtered):,} tiles with known diagnosis")
    
    return df_filtered

def perform_univariate_analysis(df, alpha=0.05):
    """Perform univariate Fisher's exact test for each cluster"""
    print("\nPerforming univariate analysis...")
    
    # Fisher's exact test for each cluster
    test_results = []
    unique_clusters = sorted(df['global_cluster_id'].unique())
    
    print(f"Testing {len(unique_clusters)} clusters...")
    
    for cluster_id in unique_clusters:
        cluster_mask = df['global_cluster_id'] == cluster_id
        
        # 2x2 contingency table
        cluster_cancer = sum((cluster_mask) & (df['diagnostic_category'] == 'cancer'))
        cluster_no_cancer = sum((cluster_mask) & (df['diagnostic_category'] == 'no_cancer'))
        other_cancer = sum((~cluster_mask) & (df['diagnostic_category'] == 'cancer'))
        other_no_cancer = sum((~cluster_mask) & (df['diagnostic_category'] == 'no_cancer'))
        
        if cluster_cancer + cluster_no_cancer > 0 and other_cancer + other_no_cancer > 0:
            try:
                odds_ratio, p_fisher = fisher_exact([[cluster_cancer, cluster_no_cancer],
                                                   [other_cancer, other_no_cancer]])
                
                cluster_cancer_prop = cluster_cancer / (cluster_cancer + cluster_no_cancer)
                overall_cancer_prop = (cluster_cancer + other_cancer) / len(df)
                
                enriched_in = 'cancer' if cluster_cancer_prop > overall_cancer_prop else 'no_cancer'
                
                test_result = {
                    'global_cluster_id': cluster_id,
                    'cluster_cancer': cluster_cancer,
                    'cluster_no_cancer': cluster_no_cancer,
                    'cluster_total': cluster_cancer + cluster_no_cancer,
                    'cluster_cancer_prop': cluster_cancer_prop,
                    'overall_cancer_prop': overall_cancer_prop,
                    'odds_ratio': odds_ratio,
                    'p_fisher': p_fisher,
                    'enriched_in': enriched_in,
                    'significant': p_fisher < alpha
                }
                
                test_results.append(test_result)
                
            except Exception as e:
                print(f"Failed to test cluster {cluster_id}: {e}")
    
    if test_results:
        test_df = pd.DataFrame(test_results)
        
        # Multiple testing correction
        _, p_corrected, _, _ = multipletests(test_df['p_fisher'], alpha=alpha, method='bonferroni')
        test_df['p_bonferroni'] = p_corrected
        test_df['significant_bonferroni'] = p_corrected < alpha
        
        # FDR correction
        _, p_fdr, _, _ = multipletests(test_df['p_fisher'], alpha=alpha, method='fdr_bh')
        test_df['p_fdr'] = p_fdr
        test_df['significant_fdr'] = p_fdr < alpha
        
        n_significant = test_df['significant'].sum()
        n_significant_bonferroni = test_df['significant_bonferroni'].sum()
        n_significant_fdr = test_df['significant_fdr'].sum()
        
        print(f"Univariate results:")
        print(f"  • Significant clusters (p < {alpha}): {n_significant}/{len(test_df)}")
        print(f"  • Significant after Bonferroni: {n_significant_bonferroni}/{len(test_df)}")
        print(f"  • Significant after FDR: {n_significant_fdr}/{len(test_df)}")
        
        return test_df
    else:
        print("No valid univariate tests performed")
        return None

def create_proportion_plot(df, output_dir):
    """Create proportion plot showing cluster distribution by diagnosis"""
    print("Creating cluster proportion plot...")
    
    # Ensure output directory exists
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Calculate proportions
    crosstab = pd.crosstab(df['diagnostic_category'], df['global_cluster_id'], normalize='index')
    
    # Create the plot
    plt.figure(figsize=(16, 8))
    
    # Get cluster order by size
    cluster_sizes = df['global_cluster_id'].value_counts().sort_values(ascending=False)
    cluster_order = cluster_sizes.index.tolist()
    
    # Reorder columns
    crosstab = crosstab.reindex(columns=cluster_order)
    
    # Create stacked bar plot
    ax = crosstab.T.plot(kind='bar', stacked=True, figsize=(16, 8), 
                        color=['#c85450', '#5a8fc4'], width=0.8)
    
    plt.title('Cluster Distribution by Diagnosis\n(Proportion of each diagnosis within each cluster)', 
              fontsize=14, pad=20)
    plt.xlabel('Global Cluster ID', fontsize=12)
    plt.ylabel('Proportion', fontsize=12)
    plt.legend(title='Diagnosis', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha='right')
    
    # Add cluster size annotations
    for i, cluster_id in enumerate(cluster_order):
        cluster_size = cluster_sizes[cluster_id]
        plt.text(i, 1.02, f'n={cluster_size}', ha='center', va='bottom', 
                fontsize=8, rotation=0)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'cluster_proportions_by_diagnosis.png', 
                dpi=150, bbox_inches='tight')
    plt.close()
    
    # Only keep the cluster proportions by diagnosis plot
    
    print("Proportion plots saved")
    return crosstab, None

def perform_multivariate_analysis(df, min_cluster_size=2000, alpha=0.05):
    """Perform multivariate analysis using logistic regression"""
    if not SKLEARN_AVAILABLE:
        print("Scikit-learn not available - skipping multivariate analysis")
        return None
    
    print(f"\nPerforming multivariate analysis (clusters with >{min_cluster_size} tiles)...")
    
    # Filter clusters by size
    cluster_sizes = df['global_cluster_id'].value_counts()
    large_clusters = cluster_sizes[cluster_sizes > min_cluster_size].index.tolist()
    
    print(f"Large clusters (>{min_cluster_size} tiles): {len(large_clusters)}")
    print(f"Clusters: {sorted(large_clusters)}")
    
    if len(large_clusters) < 2:
        print("Not enough large clusters for multivariate analysis")
        return None
    
    # Create binary features for each large cluster
    df_mv = df.copy()
    
    # Create cluster binary features
    for cluster_id in large_clusters:
        df_mv[f'cluster_{cluster_id}'] = (df_mv['global_cluster_id'] == cluster_id).astype(int)
    
    # Prepare target variable (1 = cancer, 0 = no_cancer)
    y = (df_mv['diagnostic_category'] == 'cancer').astype(int)
    
    # Feature matrix
    feature_cols = [f'cluster_{cid}' for cid in large_clusters]
    X = df_mv[feature_cols].values
    
    print(f"Feature matrix: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target distribution: {y.sum()} cancer, {(~y.astype(bool)).sum()} no_cancer")
    
    # Fit logistic regression
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(X_scaled, y)
    
    # Get predictions and probabilities
    y_pred = lr.predict(X_scaled)
    y_prob = lr.predict_proba(X_scaled)[:, 1]
    
    # Calculate AUC
    auc_score = roc_auc_score(y, y_prob)
    
    print(f"Logistic Regression AUC: {auc_score:.3f}")
    
    # Get feature coefficients
    coefficients = pd.DataFrame({
        'cluster_id': large_clusters,
        'coefficient': lr.coef_[0],
        'abs_coefficient': np.abs(lr.coef_[0])
    }).sort_values('abs_coefficient', ascending=False)
    
    print("Top cluster associations:")
    for _, row in coefficients.head(10).iterrows():
        direction = "cancer" if row['coefficient'] > 0 else "no_cancer"
        print(f"  • Cluster {int(row['cluster_id']):3d}: {row['coefficient']:+.3f} ({direction})")
    
    # Cluster pair analysis removed
    combo_df = None
    
    return {
        'logistic_regression': {
            'coefficients': coefficients,
            'auc_score': auc_score,
            'model': lr,
            'scaler': scaler
        },
        'large_clusters': large_clusters
    }

def create_univariate_visualizations(test_results, output_dir):
    """Create visualizations for univariate analysis"""
    if test_results is None or len(test_results) == 0:
        return
    
    print("Creating univariate visualizations...")
    
    # Ensure output directory exists
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("Univariate visualizations saved")

def create_multivariate_visualizations(mv_results, output_dir):
    """Create visualizations for multivariate analysis"""
    if mv_results is None:
        return
    
    print("Creating multivariate visualizations...")
    
    # Ensure output directory exists
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Coefficient plot
    coefficients = mv_results['logistic_regression']['coefficients']
    
    plt.figure(figsize=(10, max(6, len(coefficients) * 0.4)))
    
    y_positions = range(len(coefficients))
    colors = ['#c85450' if coef > 0 else '#5a8fc4' for coef in coefficients['coefficient']]
    
    plt.barh(y_positions, coefficients['coefficient'], color=colors, alpha=0.7, edgecolor='black')
    plt.axvline(x=0, color='black', linestyle='--', alpha=0.7)
    
    plt.yticks(y_positions, [f"Cluster {int(cid)}" for cid in coefficients['cluster_id']])
    plt.xlabel('Logistic Regression Coefficient')
    plt.ylabel('Cluster')
    plt.title(f'Multivariate Analysis: Cluster Coefficients\n(AUC: {mv_results["logistic_regression"]["auc_score"]:.3f})')
    plt.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'multivariate_coefficients.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Cluster pair analysis removed - no combination plots
    print("Multivariate visualizations saved")

def create_slide_composition_heatmap(df, output_dir):
    """Create heatmap showing cluster composition for each slide"""
    print("Creating slide composition heatmap...")
    
    # Ensure output directory exists
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Calculate slide-cluster composition
    slide_cluster_counts = df.groupby(['slide_name', 'global_cluster_id']).size().unstack(fill_value=0)
    
    # Convert to percentages (proportion of each cluster within each slide)
    slide_cluster_props = slide_cluster_counts.div(slide_cluster_counts.sum(axis=1), axis=0) * 100
    
    # Get diagnostic information for each slide
    slide_diagnostics = df.groupby('slide_name')['diagnostic_category'].first()
    
    # Sort slides by diagnostic category
    cancer_slides = slide_diagnostics[slide_diagnostics == 'cancer'].index.tolist()
    no_cancer_slides = slide_diagnostics[slide_diagnostics == 'no_cancer'].index.tolist()
    sorted_slides = cancer_slides + no_cancer_slides
    
    # Reorder the heatmap data
    slide_cluster_props_sorted = slide_cluster_props.reindex(sorted_slides)
    
    # Create the heatmap - FLIPPED: clusters on Y-axis, slides on X-axis
    plt.figure(figsize=(max(12, len(sorted_slides) * 0.2), 16))
    
    # Transpose the data to flip axes
    slide_cluster_props_transposed = slide_cluster_props_sorted.T
    
    # Create heatmap
    im = plt.imshow(slide_cluster_props_transposed.values, aspect='auto', cmap='viridis', 
                    interpolation='nearest')
    
    # Set ticks and labels - FLIPPED
    plt.xticks(range(len(sorted_slides)), 
               [s[:15] + '...' if len(s) > 15 else s for s in sorted_slides], 
               rotation=90, ha='center', fontsize=8)
    plt.yticks(range(len(slide_cluster_props_transposed.index)), 
               [f"C{int(c)}" for c in slide_cluster_props_transposed.index], 
               fontsize=10)
    
    # Add colorbar
    cbar = plt.colorbar(im, shrink=0.6)
    cbar.set_label('Cluster Abundance (%)', rotation=270, labelpad=20)
    
    # Add diagnostic annotation at the top
    ax = plt.gca()
    
    # Create diagnostic color bar
    diagnostic_colors = []
    for slide in sorted_slides:
        if slide_diagnostics[slide] == 'cancer':
            diagnostic_colors.append('#c85450')  # Red for cancer
        else:
            diagnostic_colors.append('#5a8fc4')  # Blue for no cancer
    
    # Add colored rectangles at the top
    for i, color in enumerate(diagnostic_colors):
        rect = plt.Rectangle((i-0.4, -1.5), 0.8, 0.8, facecolor=color, edgecolor='black', linewidth=0.5)
        ax.add_patch(rect)
    
    # Extend y-axis to show the diagnostic annotation
    plt.ylim(-2, len(slide_cluster_props_transposed.index))
    
    plt.title('Slide Composition Heatmap: Cluster Abundance per Slide\n(Red bar = Cancer, Blue bar = No Cancer)', 
              fontsize=14, pad=30)
    plt.ylabel('Global Cluster ID', fontsize=12)
    plt.xlabel('Slide Name', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'slide_composition_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save the data
    slide_cluster_props_sorted.to_csv(Path(output_dir) / 'slide_composition_matrix.csv')
    
    print(f"Slide composition heatmap saved ({len(sorted_slides)} slides, {len(slide_cluster_props_sorted.columns)} clusters)")
    
    return slide_cluster_props_sorted, slide_diagnostics

def create_diagnostic_composition_heatmap(df, output_dir):
    """Create heatmap showing cluster composition by diagnostic category"""
    print("Creating diagnostic composition heatmap...")
    
    # Ensure output directory exists
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Calculate diagnostic-cluster composition
    diagnostic_cluster_counts = df.groupby(['diagnostic_category', 'global_cluster_id']).size().unstack(fill_value=0)
    
    # Convert to percentages (proportion of each cluster within each diagnostic category)
    diagnostic_cluster_props = diagnostic_cluster_counts.div(diagnostic_cluster_counts.sum(axis=1), axis=0) * 100
    
    # Ensure we have both categories
    if 'cancer' not in diagnostic_cluster_props.index:
        diagnostic_cluster_props.loc['cancer'] = 0
    if 'no_cancer' not in diagnostic_cluster_props.index:
        diagnostic_cluster_props.loc['no_cancer'] = 0
    
    # Reorder to have cancer first, then no_cancer
    diagnostic_cluster_props = diagnostic_cluster_props.reindex(['cancer', 'no_cancer'])
    
    # Create the heatmap - FLIPPED: clusters on Y-axis, diagnosis on X-axis
    plt.figure(figsize=(8, 20))
    
    # Transpose the data to flip axes
    diagnostic_cluster_props_transposed = diagnostic_cluster_props.T
    
    # Create heatmap
    im = plt.imshow(diagnostic_cluster_props_transposed.values, aspect='auto', cmap='viridis', 
                    interpolation='nearest')
    
    # Set ticks and labels - FLIPPED
    plt.xticks(range(len(diagnostic_cluster_props_transposed.columns)), 
               ['Cancer', 'No Cancer'], fontsize=14)
    plt.yticks(range(len(diagnostic_cluster_props_transposed.index)), 
               [f"C{int(c)}" for c in diagnostic_cluster_props_transposed.index], 
               fontsize=10)
    
    # Add colorbar
    cbar = plt.colorbar(im, shrink=0.6)
    cbar.set_label('Cluster Abundance (%)', rotation=270, labelpad=20)
    
    # Add text annotations with percentages - FLIPPED coordinates
    for i in range(len(diagnostic_cluster_props_transposed.index)):
        for j in range(len(diagnostic_cluster_props_transposed.columns)):
            value = diagnostic_cluster_props_transposed.iloc[i, j]
            if value > 0.1:  # Only show text for values > 0.1%
                plt.text(j, i, f'{value:.1f}%', ha='center', va='center', 
                        color='white' if value > diagnostic_cluster_props_transposed.values.max()/2 else 'black',
                        fontsize=8)
    
    plt.title('Diagnostic Composition Heatmap: Cluster Abundance by Diagnosis', 
              fontsize=14, pad=20)
    plt.ylabel('Global Cluster ID', fontsize=12)
    plt.xlabel('Diagnostic Category', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'diagnostic_composition_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Create difference heatmap (cancer - no_cancer) - FLIPPED: clusters on Y-axis
    plt.figure(figsize=(6, 20))
    
    difference = diagnostic_cluster_props.loc['cancer'] - diagnostic_cluster_props.loc['no_cancer']
    
    # Create heatmap with diverging colormap - FLIPPED to vertical
    im = plt.imshow(difference.values.reshape(-1, 1), aspect='auto', cmap='RdBu_r', 
                    vmin=-difference.abs().max(), vmax=difference.abs().max(),
                    interpolation='nearest')
    
    plt.xticks([0], ['Cancer - No Cancer'], fontsize=12)
    plt.yticks(range(len(difference.index)), 
               [f"C{int(c)}" for c in difference.index], 
               fontsize=10)
    
    # Add colorbar
    cbar = plt.colorbar(im, shrink=0.6)
    cbar.set_label('Abundance Difference (%)', rotation=270, labelpad=20)
    
    # Add text annotations - FLIPPED coordinates
    for j in range(len(difference.index)):
        value = difference.iloc[j]
        if abs(value) > 0.1:  # Only show text for values > 0.1%
            plt.text(0, j, f'{value:+.1f}%', ha='center', va='center', 
                    color='white' if abs(value) > difference.abs().max()/2 else 'black',
                    fontsize=8)
    
    plt.title('Cluster Abundance Difference: Cancer vs No Cancer\n(Red = More in Cancer, Blue = More in No Cancer)', 
              fontsize=14, pad=20)
    plt.ylabel('Global Cluster ID', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'diagnostic_difference_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save the data
    diagnostic_cluster_props.to_csv(Path(output_dir) / 'diagnostic_composition_matrix.csv')
    difference.to_csv(Path(output_dir) / 'diagnostic_difference_matrix.csv')
    
    print(f"Diagnostic composition heatmaps saved ({len(diagnostic_cluster_props.columns)} clusters)")
    
    return diagnostic_cluster_props, difference

def create_survival_data_excel(df, slide_composition_data, output_dir, clinical_file='data_clinical_outcomes.xlsx'):
    """Create survival data Excel file combining clinical data with cluster proportions"""
    
    if not EXCEL_AVAILABLE:
        print("Warning: openpyxl not available - skipping survival data Excel creation")
        return None
    
    print("Creating survival data Excel file...")
    
    # Ensure output directory exists
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Check if clinical file exists
    clinical_path = Path(clinical_file)
    if not clinical_path.exists():
        print(f"Warning: Clinical outcomes file not found: {clinical_file}")
        print("Creating survival data with cluster proportions only...")
        
        # Create survival data with only cluster proportions
        survival_data = slide_composition_data.copy()
        survival_data.reset_index(inplace=True)
        
        # Extract PATH_ID from slide_name by removing the suffix
        survival_data['PATH_ID'] = survival_data['slide_name'].str.split('-').str[0]
        
        # Add empty clinical columns
        survival_data['Gender'] = ''
        survival_data['DOB'] = ''
        survival_data['SURGERY_SPECIMEN'] = ''
        survival_data['DATE_DIAGNOSIS'] = ''
        
        # Identify cluster columns from the slide composition data
        cluster_cols = [col for col in survival_data.columns if col != 'PATH_ID' and str(col).isdigit()]
        
        # Reorder columns
        clinical_cols = ['PATH_ID', 'Gender', 'DOB', 'SURGERY_SPECIMEN', 'DATE_DIAGNOSIS']
        survival_data = survival_data[clinical_cols + cluster_cols]
        
    else:
        try:
            # Load clinical data
            print(f"Loading clinical data from: {clinical_file}")
            clinical_df = pd.read_excel(clinical_path)
            
            print(f"Clinical data columns: {list(clinical_df.columns)}")
            print(f"Clinical data shape: {clinical_df.shape}")
            
            # Check if PATH_ID column exists (should be second column)
            if len(clinical_df.columns) < 2:
                print("Error: Clinical file must have at least 2 columns")
                return None
            
            # Use second column as PATH_ID (index 1)
            path_id_col = clinical_df.columns[1]
            print(f"Using column '{path_id_col}' as PATH_ID")
            
            # Rename the PATH_ID column for consistency
            clinical_df = clinical_df.rename(columns={path_id_col: 'PATH_ID'})
            
            # Standardize column names for compatibility
            column_mapping = {
                'GENDER': 'Gender',
                'DOB': 'DOB',
                'SURGERY_SPECIMEN': 'SURGERY_SPECIMEN',
                'DATE_DIAGNOSIS': 'DATE_DIAGNOSIS'
            }
            
            # Apply column mapping for existing columns
            for old_name, new_name in column_mapping.items():
                if old_name in clinical_df.columns:
                    clinical_df = clinical_df.rename(columns={old_name: new_name})
            
            # Get cluster composition data
            slide_composition_df = slide_composition_data.copy()
            slide_composition_df.reset_index(inplace=True)
            
            # Extract PATH_ID from slide_name by removing the suffix (e.g., "22HI050183-1-A02-1" -> "22HI050183")
            slide_composition_df['PATH_ID'] = slide_composition_df['slide_name'].str.split('-').str[0]
            
            print(f"Slide composition data shape: {slide_composition_df.shape}")
            print(f"Slide composition columns: {list(slide_composition_df.columns)}")
            
            # Merge clinical data with cluster proportions
            survival_data = clinical_df.merge(slide_composition_df, on='PATH_ID', how='left')
            
            print(f"Merged data shape: {survival_data.shape}")
            
            # Fill missing cluster proportions with 0
            cluster_cols = [col for col in slide_composition_df.columns if col != 'PATH_ID']
            for col in cluster_cols:
                survival_data[col] = survival_data[col].fillna(0)
            
            print(f"Added {len(cluster_cols)} cluster columns to clinical data")
            
        except Exception as e:
            print(f"Error loading clinical data: {e}")
            print("Creating survival data with cluster proportions only...")
            
            # Fallback: create survival data with only cluster proportions
            survival_data = slide_composition_data.copy()
            survival_data.reset_index(inplace=True)
            survival_data.rename(columns={'slide_name': 'PATH_ID'}, inplace=True)
            
            # Add empty clinical columns
            survival_data['Gender'] = ''
            survival_data['DOB'] = ''
            survival_data['SURGERY_SPECIMEN'] = ''
            survival_data['DATE_DIAGNOSIS'] = ''
    
    # Keep all original clinical columns + add cluster columns
    # Cluster columns are the numeric columns from slide composition
    cluster_cols = [col for col in survival_data.columns if str(col).isdigit()]
    
    print(f"Final data: {len(survival_data)} patients, {len(cluster_cols)} cluster columns")
    print(f"Cluster range: {min([int(c) for c in cluster_cols])} to {max([int(c) for c in cluster_cols])}")
    
    # Sort cluster columns numerically
    cluster_cols_sorted = sorted(cluster_cols, key=lambda x: int(x))
    
    # Rename cluster columns to Cluster1, Cluster2, etc.
    cluster_rename_dict = {}
    for i, col in enumerate(cluster_cols_sorted):
        cluster_rename_dict[col] = f'Cluster{i+1}'
    
    survival_data = survival_data.rename(columns=cluster_rename_dict)
    
    # Save to Excel
    excel_path = output_path / 'survival_data.xlsx'
    survival_data.to_excel(excel_path, index=False)
    
    print(f"Survival data Excel file saved: {excel_path}")
    print(f"Shape: {survival_data.shape}")
    print(f"Columns: {list(survival_data.columns)}")
    
    # Print summary statistics
    cluster_cols_final = [col for col in survival_data.columns if col.startswith('Cluster')]
    print(f"Cluster columns: {len(cluster_cols_final)}")
    
    # Show sample of data
    print("\nSample of survival data:")
    print(survival_data.head())
    
    return survival_data

def perform_debug_model_training(df, output_dir):
    """
    Debug mode: Train and save XGBoost model quickly without SHAP analysis
    """
    if not SHAP_AVAILABLE:
        print("XGBoost not available - cannot train model")
        return None
        
    print("\n🔧 DEBUG MODE: Quick model training and saving...")
    
    # 1. Aggregate data to slide level (same as SHAP analysis)
    slide_level_counts = df.pivot_table(index='slide_name', 
                                        columns='global_cluster_id', 
                                        aggfunc='size', 
                                        fill_value=0)
    
    # Normalize to proportions
    slide_level_proportions = slide_level_counts.div(slide_level_counts.sum(axis=1), axis=0)
    slide_level_proportions.columns = [f"Cluster_{int(col)}" for col in slide_level_proportions.columns]
    
    # Get slide diagnostics
    slide_diagnostics = df.groupby('slide_name')['diagnostic_category'].first()
    
    # Prepare features and target
    X_slides = slide_level_proportions
    y_slides = (slide_diagnostics[X_slides.index] == 'cancer').astype(int)
    
    print(f"Training data: {X_slides.shape[0]} slides, {X_slides.shape[1]} features")
    print(f"Target distribution: {y_slides.sum()} cancer, {(~y_slides.astype(bool)).sum()} no_cancer")
    
    # Check if we have both classes
    if len(np.unique(y_slides)) < 2:
        print("Error: Need both cancer and no_cancer cases for model training")
        return None
    
    # 2. Train XGBoost model (simplified, fast)
    print("Training XGBoost model (debug mode - fast settings)...")
    try:
        model = xgboost.XGBClassifier(
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42,
            n_estimators=50,  # Reduced for speed
            max_depth=3,      # Reduced for speed
            learning_rate=0.1 # Higher for faster convergence
        )
        
        model.fit(X_slides, y_slides)
        print("✅ XGBoost model training completed")
        
        # Quick evaluation
        y_pred_proba = model.predict_proba(X_slides)[:, 1]
        from sklearn.metrics import roc_auc_score
        auc_score = roc_auc_score(y_slides, y_pred_proba)
        print(f"Model AUC (training data): {auc_score:.3f}")
        
    except Exception as e:
        print(f"❌ Model training failed: {e}")
        return None
    
    # 3. Save model (same as full SHAP analysis)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("🔧 Saving XGBoost model for spatial analysis...")
    print(f"🔧 Output path: {output_path}")
    try:
        model_save_path = output_path / 'slide_level_model.joblib'
        print(f"🔧 Model save path: {model_save_path}")
        
        model_data = {
            'model': model,
            'feature_names': model.get_booster().feature_names,
            'slide_proportions_example': slide_level_proportions.head(),
            'training_info': {
                'n_slides_train': len(X_slides),
                'n_slides_test': 0,
                'auc_score': auc_score,
                'model_params': model.get_params(),
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'debug_mode': True,
                'optimized_with_optuna': False,
                'optuna_best_params': None,
                'optimization_method': 'Debug mode - fast training'
            }
        }
        print("🔧 Model data prepared, attempting to save...")
        joblib.dump(model_data, model_save_path)
        
        # Verify the file was created
        if model_save_path.exists():
            file_size = model_save_path.stat().st_size
            print(f"✅ Model saved successfully to: {model_save_path}")
            print(f"✅ Model file size: {file_size / 1024:.1f} KB")
            print(f"✅ Model features: {len(model.get_booster().feature_names)}")
            print(f"✅ Model AUC: {auc_score:.3f}")
        else:
            print(f"❌ Model file was not created at: {model_save_path}")
            
    except Exception as e:
        print(f"❌ ERROR: Could not save model: {e}")
        import traceback
        print("Full traceback:")
        traceback.print_exc()
    
    return {
        'model': model,
        'X_slides': X_slides,
        'y_slides': y_slides,
        'auc_score': auc_score,
        'model_saved': model_save_path.exists() if 'model_save_path' in locals() else False,
        'model_save_path': str(model_save_path) if 'model_save_path' in locals() else None,
        'debug_mode': True
    }

def optuna_objective(trial, X, y):
    """
    Fonction objective pour l'optimisation Optuna des hyperparamètres XGBoost
    
    Args:
        trial: Trial Optuna pour suggérer les hyperparamètres
        X: Features (cuDF DataFrame ou pandas DataFrame)
        y: Labels (cuDF Series ou pandas Series)
    
    Returns:
        float: Score AUC moyen de la validation croisée
    """
    # Définit l'espace de recherche des hyperparamètres
    param = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'random_state': 42,
        'tree_method': 'hist',
        'use_label_encoder': False,
        'n_estimators': trial.suggest_int('n_estimators', 200, 1000, step=100),
        'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.1, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0, step=0.1),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0, step=0.1),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        'gamma': trial.suggest_float('gamma', 1e-8, 1.0, log=True)
    }
    
    # Détection GPU et configuration du device
    gpu_info = check_gpu_availability()
    if gpu_info['xgboost_gpu_support'] and CUDF_AVAILABLE:
        param['device'] = 'cuda'
    else:
        param['device'] = 'cpu'
    
    model = xgboost.XGBClassifier(**param)
    
    # Cross-validation manuelle (obligatoire pour cuDF avec scikit-learn)
    from sklearn.model_selection import StratifiedKFold
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    
    # Convertir en numpy pour StratifiedKFold si nécessaire
    if hasattr(y, 'to_numpy'):
        y_numpy = y.to_numpy()
    elif hasattr(y, 'values'):
        y_numpy = y.values
    else:
        y_numpy = y
    
    try:
        for train_idx, test_idx in cv.split(X, y_numpy):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            model.fit(X_train, y_train)
            preds_proba = model.predict_proba(X_test)[:, 1]
            
            # Le score AUC est calculé avec les labels de test ramenés sur CPU si nécessaire
            if hasattr(y_test, 'to_numpy'):
                y_test_numpy = y_test.to_numpy()
            elif hasattr(y_test, 'values'):
                y_test_numpy = y_test.values
            else:
                y_test_numpy = y_test
                
            score = roc_auc_score(y_test_numpy, preds_proba)
            scores.append(score)
    
    except Exception as e:
        print(f"Error in optuna trial: {e}")
        return 0.0  # Retourner un score faible en cas d'erreur
    
    return np.mean(scores)

def optimize_hyperparameters_with_optuna(X_slides, y_slides, output_dir, n_trials=100):
    """
    Optimise les hyperparamètres XGBoost avec Optuna
    
    Args:
        X_slides: Features (cuDF DataFrame ou pandas DataFrame)
        y_slides: Labels (cuDF Series ou pandas Series)
        output_dir: Répertoire de sortie
        n_trials: Nombre d'essais Optuna
    
    Returns:
        dict: Meilleurs hyperparamètres trouvés
    """
    if not OPTUNA_AVAILABLE:
        print("Optuna not available - skipping hyperparameter optimization")
        return None
    
    print(f"\n🚀 Lancement de l'optimisation des hyperparamètres avec Optuna ({n_trials} essais)...")
    print(f"Données d'optimisation: {X_slides.shape[0]} lames, {X_slides.shape[1]} features")
    
    # Créer l'étude Optuna
    study = optuna.create_study(direction='maximize', 
                               study_name='xgboost_optimization',
                               sampler=optuna.samplers.TPESampler(seed=42))
    
    # Lancer l'optimisation
    try:
        study.optimize(lambda trial: optuna_objective(trial, X_slides, y_slides), 
                      n_trials=n_trials,
                      show_progress_bar=True)
        
        # Afficher les résultats
        best_params = study.best_params
        print(f"\n🏆 Meilleurs hyperparamètres trouvés:")
        for param, value in best_params.items():
            print(f"  • {param}: {value}")
        print(f"🎯 Meilleur score AUC en CV: {study.best_value:.4f}")
        
        # Sauvegarder les résultats de l'optimisation
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        optimization_results = {
            'best_params': best_params,
            'best_value': study.best_value,
            'n_trials': len(study.trials),
            'study_name': study.study_name
        }
        
        import json
        with open(output_path / 'optuna_optimization_results.json', 'w') as f:
            json.dump(optimization_results, f, indent=2)
        
        print(f"✅ Résultats d'optimisation sauvegardés dans: {output_path / 'optuna_optimization_results.json'}")
        
        return best_params
        
    except Exception as e:
        print(f"❌ Erreur lors de l'optimisation Optuna: {e}")
        import traceback
        traceback.print_exc()
        return None

def monte_carlo_cv_with_optuna(X_slides, y_slides, output_dir, training_ratios=[1.0, 0.75, 0.5], 
                               n_iterations=10, n_trials_per_ratio=20):
    """
    Monte Carlo Cross-Validation avec optimisation Optuna pour chaque ratio de données d'entraînement
    
    Args:
        X_slides: Features (cuDF DataFrame ou pandas DataFrame)
        y_slides: Labels (cuDF Series ou pandas Series)
        output_dir: Répertoire de sortie
        training_ratios: Liste des ratios de données d'entraînement à tester
        n_iterations: Nombre d'itérations Monte Carlo par ratio
        n_trials_per_ratio: Nombre d'essais Optuna par itération
    
    Returns:
        dict: Résultats complets avec le meilleur modèle global
    """
    if not OPTUNA_AVAILABLE:
        print("❌ Optuna not available - cannot perform Monte Carlo CV with optimization")
        return None
    
    print(f"🎯 Monte Carlo Cross-Validation avec Optuna:")
    print(f"  • Ratios d'entraînement: {[f'{r*100}%' for r in training_ratios]}")
    print(f"  • Itérations par ratio: {n_iterations}")
    print(f"  • Essais Optuna par itération: {n_trials_per_ratio}")
    
    # Détecter GPU availability
    gpu_info = check_gpu_availability()
    use_gpu = gpu_info['xgboost_gpu_support'] and CUDF_AVAILABLE
    
    # Convertir en numpy pour StratifiedKFold si nécessaire
    if hasattr(y_slides, 'to_numpy'):
        y_numpy = y_slides.to_numpy()
    elif hasattr(y_slides, 'values'):
        y_numpy = y_slides.values
    else:
        y_numpy = y_slides
    
    all_results = {}
    best_model_global = None
    best_auc_global = 0.0
    colors = ['#DC143C', '#4169E1', '#2E8B57']  # Red, Blue, Green
    
    # Préparer les données pour les plots ROC
    plt.figure(figsize=(12, 10))
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', alpha=0.7, 
             label='Random Classifier (AUC = 0.500)')
    
    for ratio_idx, (ratio, color) in enumerate(zip(training_ratios, colors)):
        label = f'{ratio*100:.0f}% training'
        print(f"\n🔄 Processing {label}...")
        
        ratio_aucs = []
        ratio_best_params = []
        ratio_models = []
        all_tprs = []
        base_fpr = np.linspace(0, 1, 101)
        
        for iteration in range(n_iterations):
            print(f"  Iteration {iteration+1}/{n_iterations}...")
            
            try:
                # Stratified split pour cette itération
                from sklearn.model_selection import train_test_split
                n_train_samples = int(len(X_slides) * ratio)
                
                # Créer un sous-ensemble d'entraînement
                if ratio < 1.0:
                    train_indices = np.arange(len(X_slides))
                    train_subset, _ = train_test_split(
                        train_indices, 
                        test_size=1-ratio, 
                        stratify=y_numpy,
                        random_state=42 + iteration
                    )
                    X_train_subset = X_slides.iloc[train_subset]
                    y_train_subset = y_slides.iloc[train_subset]
                else:
                    X_train_subset = X_slides
                    y_train_subset = y_slides
                
                # Split train/test pour cette itération
                if hasattr(y_train_subset, 'to_numpy'):
                    y_subset_numpy = y_train_subset.to_numpy()
                elif hasattr(y_train_subset, 'values'):
                    y_subset_numpy = y_train_subset.values
                else:
                    y_subset_numpy = y_train_subset
                
                train_idx, test_idx = train_test_split(
                    np.arange(len(X_train_subset)),
                    test_size=0.2,
                    stratify=y_subset_numpy,
                    random_state=42 + iteration
                )
                
                X_train_iter = X_train_subset.iloc[train_idx]
                X_test_iter = X_train_subset.iloc[test_idx]
                y_train_iter = y_train_subset.iloc[train_idx]
                y_test_iter = y_train_subset.iloc[test_idx]
                
                # Optimisation Optuna pour cette itération
                def objective_for_iteration(trial):
                    return optuna_objective_for_split(trial, X_train_iter, y_train_iter, X_test_iter, y_test_iter, use_gpu)
                
                study = optuna.create_study(
                    direction='maximize',
                    sampler=optuna.samplers.TPESampler(seed=42 + iteration)
                )
                
                study.optimize(objective_for_iteration, n_trials=n_trials_per_ratio, show_progress_bar=False)
                
                # Entraîner le meilleur modèle sur toutes les données de cette itération
                best_params = study.best_params
                best_params.update({
                    'objective': 'binary:logistic',
                    'eval_metric': 'logloss',
                    'random_state': 42,
                    'tree_method': 'hist',
                    'use_label_encoder': False,
                    'device': 'cuda' if use_gpu else 'cpu'
                })
                
                if use_gpu and 'enable_categorical' not in best_params:
                    best_params['enable_categorical'] = False
                
                final_model = xgboost.XGBClassifier(**best_params)
                final_model.fit(X_train_iter, y_train_iter)
                
                # Évaluer sur le test set
                y_pred_proba = final_model.predict_proba(X_test_iter)[:, 1]
                
                # Convertir les labels de test en numpy
                if hasattr(y_test_iter, 'to_numpy'):
                    y_test_numpy = y_test_iter.to_numpy()
                elif hasattr(y_test_iter, 'values'):
                    y_test_numpy = y_test_iter.values
                else:
                    y_test_numpy = y_test_iter
                
                iteration_auc = roc_auc_score(y_test_numpy, y_pred_proba)
                ratio_aucs.append(iteration_auc)
                ratio_best_params.append(study.best_params)
                
                # Sauvegarder le modèle si c'est le meilleur global
                if iteration_auc > best_auc_global:
                    best_auc_global = iteration_auc
                    best_model_global = {
                        'model': final_model,
                        'auc_score': iteration_auc,
                        'best_params': study.best_params,
                        'training_ratio': ratio,
                        'iteration': iteration,
                        'X_train': X_train_iter,
                        'X_test': X_test_iter,
                        'y_train': y_train_iter,
                        'y_test': y_test_iter
                    }
                
                # Calculer ROC curve pour ce modèle
                from sklearn.metrics import roc_curve
                fpr, tpr, _ = roc_curve(y_test_numpy, y_pred_proba)
                tpr_interp = np.interp(base_fpr, fpr, tpr)
                tpr_interp[0] = 0.0
                all_tprs.append(tpr_interp)
                
            except Exception as e:
                print(f"    ❌ Erreur iteration {iteration}: {e}")
                continue
        
        if ratio_aucs:
            # Statistiques pour ce ratio
            mean_auc = np.mean(ratio_aucs)
            std_auc = np.std(ratio_aucs)
            
            # Analyser la fréquence des meilleurs paramètres
            param_frequency = analyze_param_frequency(ratio_best_params)
            
            all_results[label] = {
                'mean_auc': mean_auc,
                'std_auc': std_auc,
                'auc_scores': ratio_aucs,
                'best_params_frequency': param_frequency
            }
            
            # Plot ROC curve pour ce ratio
            mean_tpr = np.mean(all_tprs, axis=0)
            std_tpr = np.std(all_tprs, axis=0)
            
            plt.plot(base_fpr, mean_tpr, color=color, linewidth=2,
                    label=f'{label} (AUC = {mean_auc:.3f} ± {std_auc:.3f})')
            
            tpr_upper = np.minimum(mean_tpr + std_tpr, 1)
            tpr_lower = np.maximum(mean_tpr - std_tpr, 0)
            plt.fill_between(base_fpr, tpr_lower, tpr_upper, color=color, alpha=0.2)
            
            print(f"  ✅ {label}: AUC = {mean_auc:.3f} ± {std_auc:.3f}")
        else:
            print(f"  ❌ {label}: Aucun résultat valide")
    
    # Finaliser et sauvegarder le plot ROC
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    plt.title('ROC Curves: Monte Carlo Cross-Validation with Optuna Optimization\n(Mean AUC ± std from Monte Carlo CV with Optuna hyperparameter optimization)', 
             fontsize=14, pad=20)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    
    # Informations sur l'échantillon
    cancer_count = y_slides.sum() if hasattr(y_slides, 'sum') else sum(y_slides == 1)
    no_cancer_count = len(y_slides) - cancer_count
    plt.text(0.6, 0.2, f'Total slides: {len(y_slides)}\nCancer: {cancer_count}, No cancer: {no_cancer_count}', 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), 
            fontsize=10, transform=plt.gca().transAxes)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path / 'monte_carlo_cv_optuna_roc_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Sauvegarder les résultats détaillés
    detailed_results = {
        'all_results': all_results,
        'best_model': best_model_global,
        'parameters': {
            'training_ratios': training_ratios,
            'n_iterations': n_iterations,
            'n_trials_per_ratio': n_trials_per_ratio,
            'use_gpu': use_gpu
        }
    }
    
    import json
    with open(output_path / 'monte_carlo_cv_optuna_results.json', 'w') as f:
        # Convertir les objets non-JSON serializable
        json_results = {
            'all_results': all_results,
            'best_model_info': {
                'auc_score': best_model_global['auc_score'],
                'best_params': best_model_global['best_params'],
                'training_ratio': best_model_global['training_ratio'],
                'iteration': best_model_global['iteration']
            },
            'parameters': detailed_results['parameters']
        }
        json.dump(json_results, f, indent=2)
    
    print(f"\n✅ Monte Carlo CV avec Optuna terminé!")
    print(f"📊 Résultats sauvegardés: {output_path / 'monte_carlo_cv_optuna_results.json'}")
    print(f"📈 Courbes ROC sauvegardées: {output_path / 'monte_carlo_cv_optuna_roc_curves.png'}")
    
    return detailed_results

def analyze_param_frequency(best_params_list):
    """Analyser la fréquence des combinaisons de paramètres"""
    if not best_params_list:
        return {}
    
    param_counts = {}
    for params in best_params_list:
        param_key = tuple(sorted(params.items()))
        param_counts[param_key] = param_counts.get(param_key, 0) + 1
    
    if param_counts:
        most_common = max(param_counts.items(), key=lambda x: x[1])
        return {
            'most_common_params': dict(most_common[0]),
            'frequency': most_common[1],
            'total_iterations': len(best_params_list)
        }
    return {}

def optuna_objective_for_split(trial, X_train, y_train, X_test, y_test, use_gpu=False):
    """Fonction objective Optuna pour un split train/test spécifique"""
    param = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'random_state': 42,
        'tree_method': 'hist',
        'use_label_encoder': False,
        'device': 'cuda' if use_gpu else 'cpu',
        'n_estimators': trial.suggest_int('n_estimators', 200, 1000, step=100),
        'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.1, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0, step=0.1),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0, step=0.1),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        'gamma': trial.suggest_float('gamma', 1e-8, 1.0, log=True)
    }
    
    if use_gpu and 'enable_categorical' not in param:
        param['enable_categorical'] = False
    
    try:
        model = xgboost.XGBClassifier(**param)
        model.fit(X_train, y_train)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Convertir les labels en numpy si nécessaire
        if hasattr(y_test, 'to_numpy'):
            y_test_numpy = y_test.to_numpy()
        elif hasattr(y_test, 'values'):
            y_test_numpy = y_test.values
        else:
            y_test_numpy = y_test
        
        return roc_auc_score(y_test_numpy, y_pred_proba)
    
    except Exception as e:
        return 0.0  # Score faible en cas d'erreur

def perform_shap_analysis(df, output_dir, optimized_params=None, n_trials=50):
    """
    Agrège les données par lame, entraîne un modèle XGBoost optimisé, et génère des plots SHAP.
    
    Args:
        df: DataFrame des données de clustering
        output_dir: Répertoire de sortie
        optimized_params: Hyperparamètres optimisés par Optuna (optionnel)
        n_trials: Nombre d'essais pour l'optimisation Optuna
    """
    if not SHAP_AVAILABLE:
        print("SHAP and XGBoost not available - skipping SHAP analysis")
        return None
        
    print("\nPerforming SHAP analysis at the slide level...")
    
    # 1. Agréger les données : Créer une matrice où chaque ligne est une lame
    # Use GPU acceleration if available
    if CUDF_AVAILABLE:
        try:
            # Convert to cuDF for GPU operations with proper data types
            df_gpu = cudf.from_pandas(df)
            
            # Ensure proper data types for pivot table operations
            df_gpu['slide_name'] = df_gpu['slide_name'].astype('str')
            df_gpu['global_cluster_id'] = df_gpu['global_cluster_id'].astype('int32')
            df_gpu['diagnostic_category'] = df_gpu['diagnostic_category'].astype('str')
            
            # Create pivot table on GPU using crosstab for better cuDF compatibility
            slide_level_counts_gpu = cudf.crosstab(df_gpu['slide_name'], df_gpu['global_cluster_id'])
            
            # Normalize using pandas (cuDF limitation workaround)
            slide_level_counts_pandas = slide_level_counts_gpu.to_pandas()
            slide_level_proportions_pandas = slide_level_counts_pandas.div(slide_level_counts_pandas.sum(axis=1), axis=0)
            slide_level_proportions_gpu = cudf.from_pandas(slide_level_proportions_pandas)
            
            # Convert column names to strings for SHAP compatibility
            slide_level_proportions_gpu.columns = [f"Cluster_{int(col)}" for col in slide_level_proportions_gpu.columns]
            
            # Get diagnostics on GPU
            slide_diagnostics_gpu = df_gpu.groupby('slide_name')['diagnostic_category'].first()
            
            # Align data
            X_slides = slide_level_proportions_gpu
            y_slides = (slide_diagnostics_gpu[X_slides.index] == 'cancer').astype(int)
            
        except Exception as e:
            print(f"GPU data preparation failed ({e}), falling back to CPU...")
            # Fallback to CPU
            slide_level_counts = df.pivot_table(index='slide_name', 
                                                columns='global_cluster_id', 
                                                aggfunc='size', 
                                                fill_value=0)
            
            slide_level_proportions = slide_level_counts.div(slide_level_counts.sum(axis=1), axis=0)
            slide_level_proportions.columns = [f"Cluster_{int(col)}" for col in slide_level_proportions.columns]
            
            slide_diagnostics = df.groupby('slide_name')['diagnostic_category'].first()
            
            X_slides = slide_level_proportions
            y_slides = (slide_diagnostics[X_slides.index] == 'cancer').astype(int)
    else:
        # CPU version
        slide_level_counts = df.pivot_table(index='slide_name', 
                                            columns='global_cluster_id', 
                                            aggfunc='size', 
                                            fill_value=0)
        
        slide_level_proportions = slide_level_counts.div(slide_level_counts.sum(axis=1), axis=0)
        slide_level_proportions.columns = [f"Cluster_{int(col)}" for col in slide_level_proportions.columns]
        
        slide_diagnostics = df.groupby('slide_name')['diagnostic_category'].first()
        
        X_slides = slide_level_proportions
        y_slides = (slide_diagnostics[X_slides.index] == 'cancer').astype(int)
    
    print(f"Aggregated data: {X_slides.shape[0]} slides, {X_slides.shape[1]} cluster features.")
    
    # Check if we have enough samples for both classes
    cancer_count = y_slides.sum()
    no_cancer_count = (y_slides == 0).sum()
    print(f"Cancer slides: {cancer_count}, No cancer slides: {no_cancer_count}")
    
    if cancer_count < 2 or no_cancer_count < 2:
        print("Not enough samples in both classes for SHAP analysis")
        return None

    # --- MONTE CARLO CROSS-VALIDATION AVEC OPTUNA SERA FAITE PLUS TARD ---
    # On supprime l'optimisation redondante ici, elle sera faite dans Monte Carlo CV
    print("\n🎯 Optimisation des hyperparamètres sera effectuée via Monte Carlo Cross-Validation avec Optuna...")
    optimized_params = None

    # --- SÉPARATION DES DONNÉES ---
    # On sépare les lames en un ensemble d'entraînement et un de test
    # stratify=y_slides est important pour garder la même proportion de cancer/no_cancer dans les deux sets
    
    # GPU-FIRST APPROACH: Keep cuDF objects as long as possible
    if CUDF_AVAILABLE and isinstance(X_slides, cudf.DataFrame):
        print("Using GPU-accelerated data preparation with cuDF")
        
        # Create indices for train/test split
        n_samples = len(X_slides)
        indices = cudf.Series(range(n_samples))
        
        # Check if we have enough samples for stratified split (minimum 2 per class)
        if cancer_count < 4 or no_cancer_count < 4:
            print("Not enough samples for stratified train/test split - using all data (no split)")
            X_train_gpu = X_slides
            X_test_gpu = X_slides
            y_train_gpu = y_slides
            y_test_gpu = y_slides
            train_indices = test_indices = indices
            print(f"Using all {n_samples} slides (no train/test split due to small sample size)")
        else:
            # Manual stratified split on GPU using cuDF
            print("Performing stratified train/test split on GPU...")
            
            # Get cancer and no_cancer indices
            cancer_mask = y_slides == 1
            no_cancer_mask = y_slides == 0
            
            cancer_indices = indices[cancer_mask]
            no_cancer_indices = indices[no_cancer_mask]
            
            # Split each class separately
            n_cancer_train = int(len(cancer_indices) * 0.8)
            n_no_cancer_train = int(len(no_cancer_indices) * 0.8)
            
            # Shuffle indices (cuDF doesn't have random_state, so we use numpy for reproducibility)
            np.random.seed(42)
            cancer_indices_shuffled = cancer_indices.to_pandas().values
            no_cancer_indices_shuffled = no_cancer_indices.to_pandas().values
            
            np.random.shuffle(cancer_indices_shuffled)
            np.random.shuffle(no_cancer_indices_shuffled)
            
            # Create train/test splits
            cancer_train_indices = cancer_indices_shuffled[:n_cancer_train]
            cancer_test_indices = cancer_indices_shuffled[n_cancer_train:]
            
            no_cancer_train_indices = no_cancer_indices_shuffled[:n_no_cancer_train]
            no_cancer_test_indices = no_cancer_indices_shuffled[n_no_cancer_train:]
            
            # Combine indices
            train_indices = np.concatenate([cancer_train_indices, no_cancer_train_indices])
            test_indices = np.concatenate([cancer_test_indices, no_cancer_test_indices])
            
            # Convert back to cuDF Series
            train_indices = cudf.Series(train_indices)
            test_indices = cudf.Series(test_indices)
            
            # Create train/test sets
            X_train_gpu = X_slides.iloc[train_indices]
            X_test_gpu = X_slides.iloc[test_indices]
            y_train_gpu = y_slides.iloc[train_indices]
            y_test_gpu = y_slides.iloc[test_indices]
            
            print(f"Training set: {len(X_train_gpu)} slides (Cancer: {y_train_gpu.sum()}, No cancer: {(y_train_gpu == 0).sum()})")
            print(f"Test set:     {len(X_test_gpu)} slides (Cancer: {y_test_gpu.sum()}, No cancer: {(y_test_gpu == 0).sum()})")
        
        # Convert to NumPy only for XGBoost training (XGBoost can handle cuDF directly)
        X_train_numpy = X_train_gpu.to_pandas().values
        X_test_numpy = X_test_gpu.to_pandas().values
        y_train_numpy = y_train_gpu.to_pandas().values
        y_test_numpy = y_test_gpu.to_pandas().values
        
        # Keep GPU objects for later use
        X_slides_gpu = X_slides
        y_slides_gpu = y_slides
        
    else:
        # CPU fallback
        print("Using CPU data preparation with pandas")
        from sklearn.model_selection import train_test_split
        
        # Convert to NumPy arrays for train_test_split
        X_slides_numpy = X_slides.values if hasattr(X_slides, 'values') else X_slides
        y_slides_numpy = y_slides.values if hasattr(y_slides, 'values') else y_slides
        
        # Check if we have enough samples for stratified split (minimum 2 per class)
        if cancer_count < 4 or no_cancer_count < 4:
            print("Not enough samples for stratified train/test split - using all data (no split)")
            X_train_numpy, X_test_numpy = X_slides_numpy, X_slides_numpy
            y_train_numpy, y_test_numpy = y_slides_numpy, y_slides_numpy
            train_indices = test_indices = np.arange(len(X_slides_numpy))
            print(f"Using all {X_slides_numpy.shape[0]} slides (no train/test split due to small sample size)")
        else:
            # Get indices for proper mapping back to original data
            indices = np.arange(len(X_slides_numpy))
            X_train_numpy, X_test_numpy, y_train_numpy, y_test_numpy, train_indices, test_indices = train_test_split(
                X_slides_numpy, y_slides_numpy, indices,
                test_size=0.2,
                random_state=42,     # Pour la reproductibilité
                stratify=y_slides_numpy    # Garde la même proportion cancer/no_cancer
            )
            
            print(f"Training set: {X_train_numpy.shape[0]} slides (Cancer: {y_train_numpy.sum()}, No cancer: {(y_train_numpy == 0).sum()})")
            print(f"Test set:     {X_test_numpy.shape[0]} slides (Cancer: {y_test_numpy.sum()}, No cancer: {(y_test_numpy == 0).sum()})")
        
        # Set GPU objects to None for CPU mode
        X_slides_gpu = None
        y_slides_gpu = None
        X_train_gpu = None
        X_test_gpu = None
        y_train_gpu = None
        y_test_gpu = None

    # 2. MONTE CARLO CROSS-VALIDATION AVEC OPTUNA
    # Cette section remplace l'entraînement simple + Monte Carlo GridSearch
    print("\n🚀 Lancement de Monte Carlo Cross-Validation avec optimisation Optuna...")
    
    try:
        monte_carlo_results = monte_carlo_cv_with_optuna(
            X_slides_gpu if X_slides_gpu is not None else X_slides,
            y_slides_gpu if y_slides_gpu is not None else y_slides,
            output_dir,
            training_ratios=[1.0, 0.75, 0.5],
            n_iterations=10,
            n_trials_per_ratio=n_trials // 3 if n_trials > 0 else 20  # Diviser les trials entre les 3 ratios
        )
        
        # --- NOUVEAU BLOC DE CODE ROBUSTE ---
        # 3. ENTRAÎNEMENT DU MODÈLE FINAL ROBUSTE
        print("\n" + "="*60)
        print("MODÈLE FINAL : Entraînement avec les hyperparamètres optimaux")
        print("="*60)

        try:
            # Étape 1 : Ignorer le "meilleur modèle" potentiellement sur-appris.
            # Nous allons récupérer les hyperparamètres du run le plus stable (100% des données).
            print("✅ Récupération des hyperparamètres stables (issus du run à 100% des données)...")

            # Vérifier si les résultats pour '100% training' existent
            if '100% training' in monte_carlo_results['all_results']:
                stable_run_key = '100% training'
            else:
                # Fallback : prendre le premier ratio disponible si 100% n'a pas été exécuté
                stable_run_key = list(monte_carlo_results['all_results'].keys())[0]
                print(f"⚠️ Le run '100% training' n'a pas été trouvé. Utilisation du premier run disponible : '{stable_run_key}'")

            stable_run_info = monte_carlo_results['all_results'][stable_run_key]
            stable_params = stable_run_info['best_params_frequency']['most_common_params']

            # L'AUC à retenir est la MOYENNE du run stable, pas le score maximal.
            stable_auc_score = stable_run_info['mean_auc']

            print(f"📊 Performance attendue (AUC moyen stable) : {stable_auc_score:.4f}")
            print(f"🛠️ Hyperparamètres retenus : {stable_params}")

            # Ajouter les paramètres fixes nécessaires pour XGBoost
            stable_params.update({
                'objective': 'binary:logistic', 'eval_metric': 'logloss', 'random_state': 42,
                'tree_method': 'hist', 'use_label_encoder': False
            })

            # Déterminer si le GPU doit être utilisé pour l'entraînement final
            gpu_info = check_gpu_availability()
            use_gpu = gpu_info['xgboost_gpu_support']
            stable_params['device'] = 'cuda' if use_gpu else 'cpu'

            # Étape 2 : Entraîner le modèle final sur 100% des données.
            print("\n💪 Entraînement du modèle final ROBUSTE sur la TOTALITÉ des données...")

            # S'assurer que les données complètes sont utilisées (X_slides, y_slides)
            final_robust_model = xgboost.XGBClassifier(**stable_params)

            # Utiliser la version pandas des données pour la compatibilité avec .fit()
            if hasattr(X_slides, 'to_pandas'):
                X_slides_pd = X_slides.to_pandas()
                y_slides_pd = y_slides.to_pandas()
            else:
                X_slides_pd = X_slides
                y_slides_pd = y_slides

            final_robust_model.fit(X_slides_pd, y_slides_pd)
            print("✅ Modèle final entraîné avec succès !")

            # Étape 3 : Utiliser ce nouveau modèle pour toutes les analyses suivantes.
            model = final_robust_model
            auc_score = stable_auc_score  # On utilise le score moyen et fiable pour les rapports
            optimized_params = stable_params  # Mettre à jour les paramètres pour la sauvegarde

        except Exception as model_error:
            print(f"❌ Erreur lors de l'entraînement du modèle final : {model_error}")
            import traceback
            traceback.print_exc()
            return None
        
    except Exception as e:
        print(f"❌ Erreur lors de Monte Carlo CV avec Optuna: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # 4. Calculer les valeurs SHAP avec le modèle final robuste
    try:
        print(f"\n🔍 Génération des valeurs SHAP avec le modèle final STABLE (AUC moyen: {auc_score:.4f})...")
        explainer = shap.TreeExplainer(model)
        
        # Utiliser toutes les données pour l'analyse SHAP avec le modèle final robuste
        # Convertir en pandas DataFrame si nécessaire pour SHAP
        if hasattr(X_slides, 'to_pandas'):
            X_slides_df = X_slides.to_pandas()
            y_slides_series = y_slides.to_pandas()
        else:
            X_slides_df = X_slides_pd if 'X_slides_pd' in locals() else X_slides
            y_slides_series = y_slides_pd if 'y_slides_pd' in locals() else y_slides
        
        shap_values = explainer(X_slides_df)
        print(f"✅ SHAP values computed successfully on all data ({X_slides_df.shape[0]} slides)")
        
        # Use all data for analysis
        X_analysis = X_slides_df
        y_analysis = y_slides_series
        
    except Exception as e:
        print(f"❌ Error computing SHAP values: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # 4. Générer les visualisations
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectory for SHAP plots
    shap_output_path = output_path / 'shap_plots'
    shap_output_path.mkdir(parents=True, exist_ok=True)
    
    # SHAP summary plot removed
    # --- GRAPHIQUE 2 : Le Force Plot (Un graphique par patient) ---
    print("Generating SHAP force plots for example slides...")
    
    # On prend 5 exemples de cancer et 5 de non-cancer du test set
    try:
        cancer_slides = y_analysis[y_analysis == 1].index[:5]
        no_cancer_slides = y_analysis[y_analysis == 0].index[:5]
        example_slides = list(cancer_slides) + list(no_cancer_slides)

        for slide_name in example_slides:
            try:
                slide_idx = X_analysis.index.get_loc(slide_name)
                diagnosis = 'cancer' if y_analysis.iloc[slide_idx] == 1 else 'no_cancer'
                
                plt.figure(figsize=(14, 6))
                # Le force plot explique la prédiction pour UNE SEULE lame
                shap.force_plot(explainer.expected_value, 
                               shap_values.values[slide_idx,:], 
                               X_analysis.iloc[slide_idx,:], 
                               matplotlib=True, 
                               show=False)
                
                plt.title(f'SHAP Force Plot: {slide_name} ({diagnosis})', fontsize=12, pad=20)
                plt.tight_layout()
                
                # Clean slide name for filename
                clean_slide_name = slide_name.replace('/', '_').replace('\\', '_').replace(' ', '_')
                plt.savefig(shap_output_path / f'shap_force_plot_{clean_slide_name}_{diagnosis}.png', 
                           dpi=150, bbox_inches='tight')
                plt.close()
                
            except Exception as e:
                print(f"Error creating force plot for slide {slide_name}: {e}")
                continue
        
        print(f"  • SHAP force plots saved for {len(example_slides)} example slides")
        
    except Exception as e:
        print(f"Error generating force plots: {e}")
    
    # --- GRAPHIQUE 3 : Bar plot des importances moyennes ---
    print("Generating SHAP feature importance plot...")
    try:
        plt.figure(figsize=(10, 8))
        
        # Calculate mean absolute SHAP values for each feature
        mean_shap_values = np.abs(shap_values.values).mean(axis=0)
        feature_names = X_analysis.columns
        
        # Sort by importance
        importance_order = np.argsort(mean_shap_values)[::-1][:20]  # Top 20
        
        # Create bar plot
        plt.barh(range(len(importance_order)), 
                mean_shap_values[importance_order], 
                color='steelblue', alpha=0.7)
        
        plt.yticks(range(len(importance_order)), 
                  [feature_names[i] for i in importance_order])
        plt.xlabel('Mean |SHAP Value|')
        plt.title('Feature Importance (Mean Absolute SHAP Values)')
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(output_path / 'shap_feature_importance.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  • SHAP feature importance plot saved")
    except Exception as e:
        print(f"Error creating SHAP feature importance plot: {e}")
    
    # --- GRAPHIQUE 4 : Clustered Global SHAP Force Plot ---
    print("Generating clustered global SHAP force plots...")
    
    def create_clustered_force_plot(shap_vals, X_data, y_data, title_suffix, filename_suffix):
        """Helper function to create clustered force plot"""
        try:
            from sklearn.cluster import AgglomerativeClustering
            from scipy.cluster.hierarchy import dendrogram, linkage
            
            print(f"  Creating {title_suffix} plot...")
            shap_matrix = shap_vals.values  # Shape: (n_slides, n_features)
            
            # Use hierarchical clustering on SHAP values
            linkage_matrix = linkage(shap_matrix, method='ward')
            clustering = AgglomerativeClustering(n_clusters=min(10, len(X_data)//10), linkage='ward')
            cluster_labels = clustering.fit_predict(shap_matrix)
            
            # Order slides by cluster and within-cluster similarity
            cluster_order = []
            for cluster_id in range(max(cluster_labels) + 1):
                cluster_indices = np.where(cluster_labels == cluster_id)[0]
                if len(cluster_indices) > 1:
                    # Sub-cluster within each cluster for better ordering
                    sub_linkage = linkage(shap_matrix[cluster_indices], method='ward')
                    sub_order = dendrogram(sub_linkage, no_plot=True)['leaves']
                    cluster_order.extend(cluster_indices[sub_order])
                else:
                    cluster_order.extend(cluster_indices)
            
            # Create the global force plot visualization
            fig, ax = plt.subplots(figsize=(max(20, len(X_data) * 0.1), 12))
            
            # Colors for positive (red) and negative (blue) SHAP values
            pos_color = '#ff6b6b'
            neg_color = '#4ecdc4'
            
            # Base line (expected value)
            base_value = explainer.expected_value
            ax.axhline(y=base_value, color='black', linestyle='-', alpha=0.3, linewidth=1)
            
            # Plot each slide as a vertical stack
            x_positions = np.arange(len(cluster_order))
            
            for i, slide_idx in enumerate(cluster_order):
                slide_shap = shap_vals.values[slide_idx]
                slide_prediction = base_value + np.sum(slide_shap)
                
                # Sort features by absolute SHAP value for this slide
                feature_importance = np.argsort(np.abs(slide_shap))[::-1]
                
                # Create stacked bars for SHAP values
                cumulative = base_value
                for feat_idx in feature_importance:
                    shap_val = slide_shap[feat_idx]
                    if abs(shap_val) > 0.001:  # Only show significant contributions
                        color = pos_color if shap_val > 0 else neg_color
                        ax.bar(i, abs(shap_val), bottom=cumulative if shap_val > 0 else cumulative + shap_val,
                              color=color, alpha=0.7, width=0.8, edgecolor='white', linewidth=0.1)
                        cumulative += shap_val
                
                # Mark final prediction
                ax.plot(i, slide_prediction, 'o', color='white', markersize=2, markeredgecolor='black', markeredgewidth=0.5)
            
            # Styling
            ax.set_xlabel('Slides (ordered by explanation similarity)', fontsize=12)
            ax.set_ylabel('SHAP Value (Prediction Impact)', fontsize=12)
            ax.set_title(f'Clustered Global SHAP Force Plot - {title_suffix}\n{len(X_data)} slides ordered by explanation similarity', 
                        fontsize=14, pad=20)
            
            # Add legend
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor=pos_color, alpha=0.7, label='Positive SHAP (→ Cancer)'),
                Patch(facecolor=neg_color, alpha=0.7, label='Negative SHAP (→ No Cancer)'),
                plt.Line2D([0], [0], color='black', alpha=0.3, label=f'Expected Value ({base_value:.3f})')
            ]
            ax.legend(handles=legend_elements, loc='upper right')
            
            # Add diagnosis color bar at the bottom
            diagnosis_colors = []
            for slide_idx in cluster_order:
                if y_data.iloc[slide_idx] == 1:
                    diagnosis_colors.append('#c85450')  # Cancer - red
                else:
                    diagnosis_colors.append('#5a8fc4')  # No cancer - blue
            
            # Create diagnosis indicator
            for i, color in enumerate(diagnosis_colors):
                ax.bar(i, 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0]), 
                      bottom=ax.get_ylim()[0], color=color, alpha=0.8, width=0.8)
            
            ax.grid(True, alpha=0.3, axis='y')
            plt.tight_layout()
            plt.savefig(output_path / f'shap_clustered_global_force_plot_{filename_suffix}.png', dpi=150, bbox_inches='tight')
            plt.close()
            print(f"    • {title_suffix} force plot saved")
            
        except Exception as e:
            print(f"    Error creating {title_suffix} force plot: {e}")
            import traceback
            traceback.print_exc()
    
    try:
        # 1. Create force plot for TEST SET (if we have a separate test set)
        if X_train_numpy is not X_test_numpy:
            create_clustered_force_plot(shap_values, X_analysis, y_analysis, "Test Set", "test_set")
            
            # 2. Create force plot for ALL DATA (compute SHAP for entire dataset)
            print("  Computing SHAP values for entire dataset...")
            if X_slides_gpu is not None:
                # Use GPU data converted to pandas
                X_slides_df_all = X_slides_gpu.to_pandas()
                y_slides_series_all = y_slides_gpu.to_pandas()
            else:
                # Use CPU data
                X_slides_df_all = pd.DataFrame(X_slides_numpy, columns=X_slides.columns, index=X_slides.index)
                y_slides_series_all = pd.Series(y_slides_numpy, index=X_slides_df_all.index)
            
            shap_values_all = explainer(X_slides_df_all)
            create_clustered_force_plot(shap_values_all, X_slides_df_all, y_slides_series_all, "All Data", "all_data")
        else:
            # If no split was made, just create one plot
            create_clustered_force_plot(shap_values, X_analysis, y_analysis, "All Data (No Split)", "all_data")

    except Exception as e:
        print(f"Error creating clustered global force plots: {e}")
        import traceback
        traceback.print_exc()
    
    # --- MONTE CARLO CV AVEC OPTUNA A ÉTÉ FAIT PLUS TÔT ---
    # Les courbes ROC sont déjà générées dans monte_carlo_cv_with_optuna()
    print("✅ Monte Carlo Cross-Validation avec Optuna déjà effectué - courbes ROC disponibles")

    # --- GRAPHIQUE 6 : SHAP Waterfall Plots for Extreme Cases ---
    print("Generating SHAP waterfall plots for extreme prediction cases...")
    try:
        # Get predictions to find most extreme cases
        predictions = model.predict_proba(X_analysis)[:, 1]
        
        # Find most confident cancer and no-cancer predictions
        most_cancer_idx = np.argmax(predictions)
        most_no_cancer_idx = np.argmin(predictions)
        
        # Find cases closest to decision boundary (most uncertain)
        boundary_distance = np.abs(predictions - 0.5)
        most_uncertain_idx = np.argmin(boundary_distance)
        
        extreme_cases = [
            (most_cancer_idx, "most_confident_cancer"),
            (most_no_cancer_idx, "most_confident_no_cancer"),
            (most_uncertain_idx, "most_uncertain")
        ]
        
        for idx, case_name in extreme_cases:
            try:
                plt.figure(figsize=(12, 8))
                
                shap.waterfall_plot(shap.Explanation(
                    values=shap_values.values[idx],
                    base_values=explainer.expected_value,
                    data=X_analysis.iloc[idx].values,
                    feature_names=X_analysis.columns.tolist()
                ), max_display=15, show=False)
                
                slide_name = X_analysis.index[idx]
                prediction = predictions[idx]
                actual = 'cancer' if y_analysis.iloc[idx] == 1 else 'no_cancer'
                
                plt.title(f'SHAP Waterfall: {case_name}\nSlide: {slide_name} | Prediction: {prediction:.3f} | Actual: {actual}', 
                         fontsize=12, pad=20)
                plt.tight_layout()
                plt.savefig(shap_output_path / f'shap_waterfall_{case_name}.png', dpi=150, bbox_inches='tight')
                plt.close()
                
            except Exception as waterfall_error:
                print(f"Error creating waterfall plot for {case_name}: {waterfall_error}")
                
        print("  • SHAP waterfall plots saved")
        
    except Exception as e:
        print(f"Error creating SHAP waterfall plots: {e}")
    
    # --- SAVE MODEL FOR SPATIAL ANALYSIS ---
    print("🔧 Saving XGBoost model for spatial analysis...")
    print(f"🔧 Output path: {output_path}")
    try:
        model_save_path = output_path / 'slide_level_model.joblib'
        print(f"🔧 Model save path: {model_save_path}")
        
        # Utiliser les données complètes pour l'exemple (modèle final robuste)
        if hasattr(X_slides_pd, 'head'):
            slide_proportions_example = X_slides_pd.head()
        else:
            slide_proportions_example = X_slides_df.head() if 'X_slides_df' in locals() else pd.DataFrame(X_slides).head()
        
        model_data = {
            'model': model,
            'feature_names': model.get_booster().feature_names,
            'slide_proportions_example': slide_proportions_example,
            'training_info': {
                'n_slides_train': len(X_slides_pd),
                'n_slides_test': 0,  # Modèle final entraîné sur toutes les données
                'auc_score': auc_score,
                'model_params': model.get_params(),
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'optimized_with_optuna': True,
                'optuna_best_params': optimized_params,
                'optimization_method': 'Final Robust Model - Monte Carlo Cross-Validation with Optuna TPE Sampler',
                'training_ratio_used': 1.0,  # Modèle final utilise 100% des données
                'monte_carlo_iteration': 'Final robust model'
            }
        }
        print("🔧 Model data prepared, attempting to save...")
        joblib.dump(model_data, model_save_path)
        
        # Verify the file was created
        if model_save_path.exists():
            file_size = model_save_path.stat().st_size
            print(f"✅ Model saved successfully to: {model_save_path}")
            print(f"✅ Model file size: {file_size / 1024:.1f} KB")
            print(f"✅ Model features: {len(model.get_booster().feature_names)}")
            print(f"✅ Model AUC: {auc_score:.3f}")
        else:
            print(f"❌ Model file was not created at: {model_save_path}")
            
    except Exception as e:
        print(f"❌ ERROR: Could not save model: {e}")
        import traceback
        print("Full traceback:")
        traceback.print_exc()
    
    return {
        'model': model,
        'explainer': explainer,
        'shap_values': shap_values,
        'X_slides': X_slides_gpu.to_pandas() if X_slides_gpu is not None else X_slides,
        'y_slides': y_slides_gpu.to_pandas() if y_slides_gpu is not None else y_slides,
        'X_train': X_slides_pd,  # Modèle final entraîné sur toutes les données
        'X_test': None,  # Pas de données de test séparées pour le modèle final
        'y_train': y_slides_pd,  # Modèle final entraîné sur toutes les données
        'y_test': None,  # Pas de données de test séparées pour le modèle final
        'X_analysis': X_analysis,
        'y_analysis': y_analysis,
        'auc_score': auc_score,
        'final_model_info': {
            'training_ratio': 1.0,
            'auc_score': auc_score,
            'optimized_params': optimized_params,
            'method': 'Final robust model trained on all data'
        },
        'monte_carlo_results': monte_carlo_results,
        'optimized_params': optimized_params,
        'model_saved': model_save_path.exists() if 'model_save_path' in locals() else False,
        'model_save_path': str(model_save_path) if 'model_save_path' in locals() else None
    }

def save_results(df, univariate_results, multivariate_results, crosstab_data, slide_composition_data, shap_results, output_dir, args):
    """Save all analysis results"""
    print("Saving results...")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save univariate results
    if univariate_results is not None:
        univariate_results.to_csv(output_path / 'univariate_analysis.csv', index=False)
        
        # Summary statistics
        univariate_summary = {
            'total_clusters_tested': len(univariate_results),
            'significant_clusters_raw': int(univariate_results['significant'].sum()),
            'significant_clusters_bonferroni': int(univariate_results['significant_bonferroni'].sum()),
            'significant_clusters_fdr': int(univariate_results['significant_fdr'].sum()),
            'cancer_enriched_clusters': int((univariate_results['enriched_in'] == 'cancer').sum()),
            'no_cancer_enriched_clusters': int((univariate_results['enriched_in'] == 'no_cancer').sum()),
            'median_odds_ratio': float(univariate_results['odds_ratio'].median()),
            'max_odds_ratio': float(univariate_results['odds_ratio'].max()),
            'min_p_value': float(univariate_results['p_fisher'].min())
        }
    else:
        univariate_summary = {}
    
    # Save multivariate results
    multivariate_summary = {}
    if multivariate_results is not None:
        # Coefficients
        multivariate_results['logistic_regression']['coefficients'].to_csv(
            output_path / 'multivariate_coefficients.csv', index=False)
        
        multivariate_summary = {
            'logistic_regression_auc': float(multivariate_results['logistic_regression']['auc_score']),
            'large_clusters_count': len(multivariate_results['large_clusters']),
            'large_clusters': multivariate_results['large_clusters']
        }
    
    # Save cross-tabulation data
    if crosstab_data is not None:
        crosstab_data[0].to_csv(output_path / 'cluster_proportions_by_diagnosis.csv')
        if crosstab_data[1] is not None:
            crosstab_data[1].to_csv(output_path / 'diagnosis_proportions_by_cluster.csv')
    
    # Create survival data Excel file (optional)
    survival_data = None
    if args.generate_survival_data and slide_composition_data is not None:
        print("Generating survival data Excel file...")
        survival_data = create_survival_data_excel(df, slide_composition_data[0], output_dir, args.clinical_file)
    elif not args.generate_survival_data:
        print("Skipping survival data generation (use --generate-survival-data to enable)")
    
    # Save comprehensive metadata
    metadata = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'parameters': {
            'clustering_results': args.clustering_results,
            'univariate_analysis': args.univariate,
            'multivariate_analysis': args.multivariate,
            'alpha': args.alpha,
            'min_cluster_size_multivariate': args.min_cluster_size
        },
        'data_summary': {
            'total_tiles_analyzed': len(df),
            'unique_clusters': int(df['global_cluster_id'].nunique()),
            'cancer_tiles': int((df['diagnostic_category'] == 'cancer').sum()),
            'no_cancer_tiles': int((df['diagnostic_category'] == 'no_cancer').sum()),
            'cancer_proportion': float((df['diagnostic_category'] == 'cancer').mean())
        },
        'univariate_summary': univariate_summary,
        'multivariate_summary': multivariate_summary
    }
    
    with open(output_path / 'analysis_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("Results saved successfully!")
    print(f"Output files:")
    if args.univariate:
        print(f"  • univariate_analysis.csv - Fisher's exact test results")
    if args.multivariate:
        print(f"  • multivariate_coefficients.csv - Logistic regression coefficients")
        print(f"  • multivariate_coefficients.png - Coefficient plot")
        if SHAP_AVAILABLE:
            print(f"  • shap_feature_importance.png - SHAP feature importance")
            print(f"  • shap_clustered_global_force_plot_test_set.png - Clustered global SHAP force plot (test set)")
            print(f"  • shap_clustered_global_force_plot_all_data.png - Clustered global SHAP force plot (all data)")
            print(f"  • roc_curves_monte_carlo_cv.png - ROC curves with Monte Carlo cross-validation")
            print(f"  • shap_plots/ - Directory containing SHAP force and waterfall plots")
            
            # Report model saving status
            if shap_results and 'model_saved' in shap_results:
                if shap_results['model_saved']:
                    debug_info = " (DEBUG MODE)" if shap_results.get('debug_mode', False) else ""
                    print(f"  ✅ slide_level_model.joblib - XGBoost model saved for spatial analysis{debug_info}")
                else:
                    print(f"  ❌ slide_level_model.joblib - MODEL SAVING FAILED!")
                    if 'model_save_path' in shap_results and shap_results['model_save_path']:
                        print(f"     Expected path: {shap_results['model_save_path']}")
            else:
                print(f"  ⚠️ slide_level_model.joblib - Model saving status unknown")
    print(f"  • cluster_proportions_by_diagnosis.csv/png - Proportion analysis")
    print(f"  • slide_composition_heatmap.png - Slide composition heatmap (flipped)")
    print(f"  • slide_composition_matrix.csv - Slide composition data")
    print(f"  • diagnostic_composition_heatmap.png - Diagnostic composition heatmap (flipped)")
    print(f"  • diagnostic_difference_heatmap.png - Diagnostic difference heatmap (flipped)")
    print(f"  • diagnostic_composition_matrix.csv - Diagnostic composition data")
    print(f"  • diagnostic_difference_matrix.csv - Diagnostic difference data")
    if args.generate_survival_data and EXCEL_AVAILABLE:
        print(f"  • survival_data.xlsx - Clinical data combined with cluster proportions")
    print(f"  • analysis_metadata.json - Analysis metadata and summary")

def main():
    parser = argparse.ArgumentParser(description="Diagnosis Statistics Analysis")
    
    parser.add_argument('--clustering-results', required=True, 
                       help='Path to global clustering results CSV file')
    parser.add_argument('--output-dir', default='diagnosis_stats_results', 
                       help='Output directory (default: diagnosis_stats_results)')
    parser.add_argument('--univariate', action='store_true', 
                       help='Perform univariate analysis (Fisher\'s exact test)')
    parser.add_argument('--multivariate', action='store_true', 
                       help='Perform multivariate analysis (logistic regression)')
    parser.add_argument('--alpha', type=float, default=0.05, 
                       help='Significance level (default: 0.05)')
    parser.add_argument('--min-cluster-size', type=int, default=2000, 
                       help='Minimum cluster size for multivariate analysis (default: 2000)')
    parser.add_argument('--clinical-file', default='data_clinical_outcomes.xlsx',
                       help='Path to clinical outcomes Excel file (default: data_clinical_outcomes.xlsx)')
    parser.add_argument('--debug-model', action='store_true',
                       help='Debug mode: Skip SHAP analysis optimization, just train and save model quickly')
    parser.add_argument('--generate-survival-data', action='store_true',
                       help='Generate survival data Excel file (disabled by default for speed)')
    parser.add_argument('--optuna-trials', type=int, default=50,
                       help='Number of Optuna optimization trials (default: 50)')
    parser.add_argument('--skip-optuna', action='store_true',
                       help='Skip Optuna hyperparameter optimization and use default parameters')
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.univariate and not args.multivariate:
        print("Error: Must specify at least one analysis type (--univariate or --multivariate)")
        sys.exit(1)
    
    if args.debug_model and not args.multivariate:
        print("Error: --debug-model flag requires --multivariate analysis")
        sys.exit(1)
    
    print("Diagnosis Statistics Analysis")
    print(f"Clustering results: {args.clustering_results}")
    print(f"Output directory: {args.output_dir}")
    print(f"Analyses: {'Univariate ' if args.univariate else ''}{'Multivariate' if args.multivariate else ''}")
    print(f"Significance level: {args.alpha}")
    if args.multivariate:
        print(f"Minimum cluster size for multivariate: {args.min_cluster_size}")
        if args.debug_model:
            print("🔧 DEBUG MODE: Fast model training only (no SHAP optimization)")
        elif args.skip_optuna:
            print("⚠️ Optuna optimization: DISABLED (--skip-optuna)")
        else:
            print(f"🚀 Optuna optimization: ENABLED ({args.optuna_trials} trials)")
    print(f"Generate survival data: {'Yes' if args.generate_survival_data else 'No (use --generate-survival-data to enable)'}")
    
    # Check GPU availability and print status
    gpu_info = print_gpu_status()
    
    # Load data
    df = load_clustering_results(args.clustering_results)
    
    # Initialize results
    univariate_results = None
    multivariate_results = None
    shap_results = None
    crosstab_data = None
    
    # Create proportion plots (always done)
    crosstab_data = create_proportion_plot(df, args.output_dir)
    
    # Create heatmap visualizations (always done)
    slide_composition_data = create_slide_composition_heatmap(df, args.output_dir)
    diagnostic_composition_data = create_diagnostic_composition_heatmap(df, args.output_dir)
    
    # Perform analyses
    if args.univariate:
        univariate_results = perform_univariate_analysis(df, args.alpha)
        create_univariate_visualizations(univariate_results, args.output_dir)
    
    if args.multivariate:
        multivariate_results = perform_multivariate_analysis(df, args.min_cluster_size, args.alpha)
        create_multivariate_visualizations(multivariate_results, args.output_dir)
        
        # Choose between debug mode and full SHAP analysis
        if args.debug_model:
            print("\n🔧 DEBUG MODE ACTIVATED - Skipping full SHAP analysis and Optuna optimization")
            shap_results = perform_debug_model_training(df, args.output_dir)
        else:
            # Perform SHAP analysis with optional Optuna optimization
            if args.skip_optuna:
                print("\n⚠️ Skipping Optuna optimization as requested")
                shap_results = perform_shap_analysis(df, args.output_dir, optimized_params=None, n_trials=0)
            else:
                print(f"\n🚀 Running SHAP analysis with Optuna optimization ({args.optuna_trials} trials)")
                shap_results = perform_shap_analysis(df, args.output_dir, optimized_params=None, n_trials=args.optuna_trials)
    
    # Save results
    save_results(df, univariate_results, multivariate_results, crosstab_data, slide_composition_data, shap_results, args.output_dir, args)
    
    print(f"\nAnalysis completed! Results saved to: {args.output_dir}")

if __name__ == "__main__":
    main()
