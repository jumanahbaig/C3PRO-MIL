#!/usr/bin/env python3
"""
Diagnosis Statistics Analysis

Performs comprehensive statistical analysis of cluster-diagnosis associations using global clustering results.
Includes both univariate and multivariate analysis with enhanced visualizations.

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
    
    # Both analyses
    python 08_diagnosis_stats.py \
        --clustering-results global_clustering_results/final_clusters.csv \
        --output-dir diagnosis_stats_results \
        --univariate --multivariate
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
from itertools import combinations
from collections import defaultdict
warnings.filterwarnings("ignore")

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
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available - multivariate analysis will be limited")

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
    
    # Also create the inverse plot (diagnosis distribution by cluster)
    plt.figure(figsize=(8, 10))
    
    # Calculate proportions the other way
    crosstab_inv = pd.crosstab(df['global_cluster_id'], df['diagnostic_category'], normalize='index')
    
    # Sort by cancer proportion
    crosstab_inv = crosstab_inv.sort_values('cancer', ascending=True)
    
    ax = crosstab_inv.plot(kind='barh', stacked=True, figsize=(8, 12), 
                          color=['#c85450', '#5a8fc4'], width=0.8)
    
    plt.title('Diagnosis Distribution by Cluster\n(Proportion of each cluster by diagnosis)', 
              fontsize=14, pad=20)
    plt.xlabel('Proportion', fontsize=12)
    plt.ylabel('Global Cluster ID', fontsize=12)
    plt.legend(title='Diagnosis', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Add cluster size annotations
    cluster_sizes_dict = df['global_cluster_id'].value_counts().to_dict()
    for i, cluster_id in enumerate(crosstab_inv.index):
        cluster_size = cluster_sizes_dict[cluster_id]
        plt.text(1.02, i, f'n={cluster_size}', ha='left', va='center', 
                fontsize=8)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'diagnosis_proportions_by_cluster.png', 
                dpi=150, bbox_inches='tight')
    plt.close()
    
    print("Proportion plots saved")
    return crosstab, crosstab_inv

def perform_multivariate_analysis(df, min_cluster_size=1000, alpha=0.05):
    """Perform multivariate analysis for cluster combinations"""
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
    
    # Test cluster combinations (pairs)
    print("\nTesting cluster pair combinations...")
    combination_results = []
    
    # Test all pairs of large clusters
    for cluster1, cluster2 in combinations(large_clusters, 2):
        # Create combined feature (both clusters)
        combined_feature = ((df_mv['global_cluster_id'] == cluster1) | 
                           (df_mv['global_cluster_id'] == cluster2)).astype(int)
        
        # Create contingency table
        cancer_in_combo = sum(combined_feature & (y == 1))
        no_cancer_in_combo = sum(combined_feature & (y == 0))
        cancer_not_in_combo = sum((~combined_feature.astype(bool)) & (y == 1))
        no_cancer_not_in_combo = sum((~combined_feature.astype(bool)) & (y == 0))
        
        if (cancer_in_combo + no_cancer_in_combo > 0 and 
            cancer_not_in_combo + no_cancer_not_in_combo > 0):
            
            try:
                odds_ratio, p_fisher = fisher_exact([[cancer_in_combo, no_cancer_in_combo],
                                                   [cancer_not_in_combo, no_cancer_not_in_combo]])
                
                combo_cancer_prop = cancer_in_combo / (cancer_in_combo + no_cancer_in_combo)
                overall_cancer_prop = y.mean()
                
                enriched_in = 'cancer' if combo_cancer_prop > overall_cancer_prop else 'no_cancer'
                
                combination_results.append({
                    'cluster_1': cluster1,
                    'cluster_2': cluster2,
                    'combination': f"{cluster1}+{cluster2}",
                    'combo_cancer': cancer_in_combo,
                    'combo_no_cancer': no_cancer_in_combo,
                    'combo_total': cancer_in_combo + no_cancer_in_combo,
                    'combo_cancer_prop': combo_cancer_prop,
                    'odds_ratio': odds_ratio,
                    'p_fisher': p_fisher,
                    'enriched_in': enriched_in,
                    'significant': p_fisher < alpha
                })
                
            except Exception as e:
                print(f"Failed to test combination {cluster1}+{cluster2}: {e}")
    
    if combination_results:
        combo_df = pd.DataFrame(combination_results)
        
        # Multiple testing correction
        _, p_corrected, _, _ = multipletests(combo_df['p_fisher'], alpha=alpha, method='bonferroni')
        combo_df['p_bonferroni'] = p_corrected
        combo_df['significant_bonferroni'] = p_corrected < alpha
        
        n_significant = combo_df['significant'].sum()
        n_significant_bonferroni = combo_df['significant_bonferroni'].sum()
        
        print(f"Combination results:")
        print(f"  • Tested combinations: {len(combo_df)}")
        print(f"  • Significant combinations (p < {alpha}): {n_significant}")
        print(f"  • Significant after Bonferroni: {n_significant_bonferroni}")
        
        if n_significant_bonferroni > 0:
            print("Top significant combinations:")
            top_combos = combo_df[combo_df['significant_bonferroni']].sort_values('p_fisher').head(5)
            for _, row in top_combos.iterrows():
                print(f"  • {row['combination']}: OR={row['odds_ratio']:.2f}, p={row['p_fisher']:.2e} ({row['enriched_in']})")
    else:
        combo_df = None
    
    return {
        'logistic_regression': {
            'coefficients': coefficients,
            'auc_score': auc_score,
            'model': lr,
            'scaler': scaler
        },
        'combinations': combo_df,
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
    
    # Volcano plot
    plt.figure(figsize=(12, 8))
    
    valid_data = test_results[
        (test_results['odds_ratio'].notna()) & 
        (test_results['odds_ratio'] > 0)
    ].copy()
    
    if len(valid_data) > 0:
        # Handle infinite values for volcano plot
        valid_data['odds_ratio_clean'] = valid_data['odds_ratio'].replace([np.inf, -np.inf], 1000)
        # Cap extreme values for better visualization
        valid_data['odds_ratio_clean'] = valid_data['odds_ratio_clean'].clip(upper=1000)
        
        x_values = np.log2(valid_data['odds_ratio_clean'])
        y_values = -np.log10(valid_data['p_fisher'].clip(lower=1e-300))
        
        # Color by significance and enrichment
        colors = []
        for _, row in valid_data.iterrows():
            if row['significant_bonferroni']:
                if row['enriched_in'] == 'cancer':
                    colors.append('#c85450')  # Red for cancer enriched
                else:
                    colors.append('#5a8fc4')  # Blue for no cancer enriched
            else:
                colors.append('#999999')  # Gray for non-significant
        
        plt.scatter(x_values, y_values, c=colors, s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
        
        # Significance thresholds
        plt.axhline(y=-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p = 0.05')
        bonferroni_threshold = 0.05 / len(test_results)
        plt.axhline(y=-np.log10(bonferroni_threshold), color='red', linestyle='-', alpha=0.7, 
                   label=f'Bonferroni p = {bonferroni_threshold:.2e}')
        plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
        
        plt.xlabel('log2(Odds Ratio) - capped at 1000\n← No Cancer enriched | Cancer enriched →')
        plt.ylabel('-log10(p-value)')
        plt.title('Volcano Plot: Cluster-Diagnosis Associations (Univariate)')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(Path(output_dir) / 'volcano_plot_univariate.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    # Odds ratio forest plot
    plt.figure(figsize=(10, max(8, len(test_results) * 0.3)))
    
    # Sort by odds ratio
    plot_data = test_results.sort_values('odds_ratio', ascending=True).copy()
    
    # Handle infinite values - replace with a large value for sorting and calculations
    plot_data['odds_ratio'].replace([np.inf, -np.inf], 1000, inplace=True)
    
    # Cap (clip) values for better visualization
    OR_max_display = 100  # Adjustable value - 100 is already a very strong effect
    plot_data['odds_ratio_display'] = plot_data['odds_ratio'].clip(upper=OR_max_display)
    
    # Re-sort after handling infinite values
    plot_data = plot_data.sort_values('odds_ratio_display', ascending=True)
    
    y_positions = range(len(plot_data))
    colors = ['#c85450' if enriched == 'cancer' else '#5a8fc4' 
              for enriched in plot_data['enriched_in']]
    
    # Use the display column for the graph
    plt.barh(y_positions, plot_data['odds_ratio_display'], color=colors, alpha=0.7, edgecolor='black')
    plt.axvline(x=1, color='black', linestyle='--', alpha=0.7, label='OR = 1 (no effect)')
    
    plt.yticks(y_positions, [f"Cluster {int(cid)}" for cid in plot_data['global_cluster_id']])
    plt.xlabel('Odds Ratio (log scale, capped at 100 for display)')
    plt.ylabel('Cluster')
    plt.title('Odds Ratios for Cluster-Diagnosis Associations')
    plt.xscale('log')
    plt.grid(True, alpha=0.3, axis='x')
    
    # Add significance markers
    for i, (_, row) in enumerate(plot_data.iterrows()):
        # Use the display value to place text correctly
        if row['significant_bonferroni']:
            plt.text(row['odds_ratio_display'] * 1.1, i, '***', ha='left', va='center', fontweight='bold')
        elif row['significant_fdr']:
            plt.text(row['odds_ratio_display'] * 1.1, i, '**', ha='left', va='center', fontweight='bold')
        elif row['significant']:
            plt.text(row['odds_ratio_display'] * 1.1, i, '*', ha='left', va='center', fontweight='bold')
    
    # Add legend for capped values
    max_original_or = plot_data['odds_ratio'].max()
    if max_original_or > OR_max_display:
        plt.text(0.02, 0.98, f'Note: {(plot_data["odds_ratio"] > OR_max_display).sum()} values capped at {OR_max_display}\n(max original OR: {max_original_or:.1f})', 
                transform=plt.gca().transAxes, verticalalignment='top', 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), fontsize=9)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'odds_ratio_forest_plot.png', dpi=150, bbox_inches='tight')
    plt.close()
    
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
    
    # Combination results if available
    if mv_results['combinations'] is not None and not mv_results['combinations'].empty:
        combo_df = mv_results['combinations']
        
        # --- NOUVELLE APPROCHE POUR LE GRAPHIQUE DES COMBINAISONS ---
        # Au lieu de tracer la p-value, nous allons tracer la taille de l'effet (Odds Ratio)
        # pour les combinaisons les plus significatives (après correction).
        
        # 1. Filtrer les combinaisons significatives après correction Bonferroni
        significant_combos = combo_df[combo_df['significant_bonferroni']].copy()
        
        if not significant_combos.empty:
            # 2. Gérer les OR infinis pour la visualisation
            OR_max_display = 200  # Plafond pour une meilleure lisibilité
            significant_combos['odds_ratio_display'] = significant_combos['odds_ratio'].replace([np.inf, -np.inf], OR_max_display)
            significant_combos['odds_ratio_display'] = significant_combos['odds_ratio_display'].clip(upper=OR_max_display)

            # 3. Trier par taille de l'effet (Odds Ratio) pour trouver les plus impactantes
            # On prend les 20 plus extrêmes (les plus élevées et les plus basses)
            top_cancer = significant_combos.nlargest(10, 'odds_ratio_display')
            top_no_cancer = significant_combos.nsmallest(10, 'odds_ratio_display')
            top_combos = pd.concat([top_cancer, top_no_cancer]).sort_values('odds_ratio_display', ascending=True)
            top_combos.drop_duplicates(inplace=True)

            plt.figure(figsize=(12, max(6, len(top_combos) * 0.4)))
            
            y_positions = range(len(top_combos))
            colors = ['#c85450' if enriched == 'cancer' else '#5a8fc4' 
                      for enriched in top_combos['enriched_in']]
            
            plt.barh(y_positions, top_combos['odds_ratio_display'], color=colors, alpha=0.7, edgecolor='black')
            plt.axvline(x=1, color='black', linestyle='--', alpha=0.7, label='OR = 1 (pas d\'effet)')
            
            plt.yticks(y_positions, top_combos['combination'])
            plt.xlabel('Odds Ratio (échelle log, plafonné à 200 pour affichage)\n← Enrichi en "No Cancer" | Enrichi en "Cancer" →')
            plt.ylabel('Combinaison de Clusters')
            plt.title('Top Combinaisons de Clusters par Taille d\'Effet (Odds Ratio)')
            plt.xscale('log')  # Une échelle log est parfaite pour les Odds Ratios
            plt.grid(True, alpha=0.3, axis='x')
            
            # Ajouter une note sur le plafonnement si nécessaire
            if (significant_combos['odds_ratio'] > OR_max_display).any():
                plt.text(0.02, 0.98, f'Note: ORs plafonnés à {OR_max_display} pour la visualisation', 
                        transform=plt.gca().transAxes, verticalalignment='top', 
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), fontsize=9)

            plt.tight_layout()
            plt.savefig(Path(output_dir) / 'cluster_combinations_by_effect_size.png', dpi=150, bbox_inches='tight')
            plt.close()
            print("  • Saved new plot: cluster_combinations_by_effect_size.png")
        else:
            print("No significant combinations found after Bonferroni correction to plot.")
        
        # Keep the original p-value plot as well for comparison
        top_combos_pval = combo_df.sort_values('p_fisher').head(20).copy()
        
        plt.figure(figsize=(12, max(6, len(top_combos_pval) * 0.4)))
        
        # Replace zero p-values with a very small number to avoid log(0)
        p_value_floor = 1e-300  # This is a very low floor value
        top_combos_pval['p_fisher_display'] = top_combos_pval['p_fisher'].clip(lower=p_value_floor)
        
        y_positions = range(len(top_combos_pval))
        colors = ['#c85450' if enriched == 'cancer' else '#5a8fc4' 
                  for enriched in top_combos_pval['enriched_in']]
        
        # Use the new 'p_fisher_display' column for the graph
        plt.barh(y_positions, -np.log10(top_combos_pval['p_fisher_display']), color=colors, alpha=0.7, edgecolor='black')
        plt.axvline(x=-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p = 0.05')
        
        bonferroni_threshold = 0.05 / len(combo_df)
        plt.axvline(x=-np.log10(bonferroni_threshold), color='red', linestyle='-', alpha=0.7, 
                   label=f'Bonferroni threshold')
        
        plt.yticks(y_positions, top_combos_pval['combination'])
        plt.xlabel('-log10(p-value) - floor at 1e-300')
        plt.ylabel('Cluster Combination')
        plt.title('Top Cluster Combination Associations (by p-value)')
        plt.grid(True, alpha=0.3, axis='x')
        plt.legend()
        
        # Add note about floored values if any exist
        n_floored = (top_combos_pval['p_fisher'] == 0).sum()
        if n_floored > 0:
            plt.text(0.02, 0.98, f'Note: {n_floored} p-values floored at 1e-300\n(originally p=0)', 
                    transform=plt.gca().transAxes, verticalalignment='top', 
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), fontsize=9)
        
        plt.tight_layout()
        plt.savefig(Path(output_dir) / 'cluster_combinations_by_pvalue.png', dpi=150, bbox_inches='tight')
        plt.close()
    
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
    
    # Create the heatmap
    plt.figure(figsize=(20, max(12, len(sorted_slides) * 0.3)))
    
    # Create heatmap
    im = plt.imshow(slide_cluster_props_sorted.values, aspect='auto', cmap='viridis', 
                    interpolation='nearest')
    
    # Set ticks and labels
    plt.yticks(range(len(sorted_slides)), sorted_slides, fontsize=8)
    plt.xticks(range(len(slide_cluster_props_sorted.columns)), 
               [f"C{int(c)}" for c in slide_cluster_props_sorted.columns], 
               rotation=45, ha='right', fontsize=8)
    
    # Add colorbar
    cbar = plt.colorbar(im, shrink=0.8)
    cbar.set_label('Cluster Abundance (%)', rotation=270, labelpad=20)
    
    # Add diagnostic annotation on the left
    ax = plt.gca()
    
    # Create diagnostic color bar
    diagnostic_colors = []
    for slide in sorted_slides:
        if slide_diagnostics[slide] == 'cancer':
            diagnostic_colors.append('#c85450')  # Red for cancer
        else:
            diagnostic_colors.append('#5a8fc4')  # Blue for no cancer
    
    # Add colored rectangles on the left side
    for i, color in enumerate(diagnostic_colors):
        rect = plt.Rectangle((-1.5, i-0.4), 0.8, 0.8, facecolor=color, edgecolor='black', linewidth=0.5)
        ax.add_patch(rect)
    
    # Extend x-axis to show the diagnostic annotation
    plt.xlim(-2, len(slide_cluster_props_sorted.columns))
    
    plt.title('Slide Composition Heatmap: Cluster Abundance per Slide\n(Red bar = Cancer, Blue bar = No Cancer)', 
              fontsize=14, pad=20)
    plt.xlabel('Global Cluster ID', fontsize=12)
    plt.ylabel('Slide Name', fontsize=12)
    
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
    
    # Create the heatmap
    plt.figure(figsize=(20, 6))
    
    # Create heatmap
    im = plt.imshow(diagnostic_cluster_props.values, aspect='auto', cmap='viridis', 
                    interpolation='nearest')
    
    # Set ticks and labels
    plt.yticks(range(len(diagnostic_cluster_props.index)), 
               ['Cancer', 'No Cancer'], fontsize=12)
    plt.xticks(range(len(diagnostic_cluster_props.columns)), 
               [f"C{int(c)}" for c in diagnostic_cluster_props.columns], 
               rotation=45, ha='right', fontsize=10)
    
    # Add colorbar
    cbar = plt.colorbar(im, shrink=0.8)
    cbar.set_label('Cluster Abundance (%)', rotation=270, labelpad=20)
    
    # Add text annotations with percentages
    for i in range(len(diagnostic_cluster_props.index)):
        for j in range(len(diagnostic_cluster_props.columns)):
            value = diagnostic_cluster_props.iloc[i, j]
            if value > 0.1:  # Only show text for values > 0.1%
                plt.text(j, i, f'{value:.1f}%', ha='center', va='center', 
                        color='white' if value > diagnostic_cluster_props.values.max()/2 else 'black',
                        fontsize=8)
    
    plt.title('Diagnostic Composition Heatmap: Cluster Abundance by Diagnosis', 
              fontsize=14, pad=20)
    plt.xlabel('Global Cluster ID', fontsize=12)
    plt.ylabel('Diagnostic Category', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'diagnostic_composition_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Create difference heatmap (cancer - no_cancer)
    plt.figure(figsize=(20, 4))
    
    difference = diagnostic_cluster_props.loc['cancer'] - diagnostic_cluster_props.loc['no_cancer']
    
    # Create heatmap with diverging colormap
    im = plt.imshow(difference.values.reshape(1, -1), aspect='auto', cmap='RdBu_r', 
                    vmin=-difference.abs().max(), vmax=difference.abs().max(),
                    interpolation='nearest')
    
    plt.yticks([0], ['Cancer - No Cancer'], fontsize=12)
    plt.xticks(range(len(difference.index)), 
               [f"C{int(c)}" for c in difference.index], 
               rotation=45, ha='right', fontsize=10)
    
    # Add colorbar
    cbar = plt.colorbar(im, shrink=0.8)
    cbar.set_label('Abundance Difference (%)', rotation=270, labelpad=20)
    
    # Add text annotations
    for j in range(len(difference.index)):
        value = difference.iloc[j]
        if abs(value) > 0.1:  # Only show text for values > 0.1%
            plt.text(j, 0, f'{value:+.1f}%', ha='center', va='center', 
                    color='white' if abs(value) > difference.abs().max()/2 else 'black',
                    fontsize=8)
    
    plt.title('Cluster Abundance Difference: Cancer vs No Cancer\n(Red = More in Cancer, Blue = More in No Cancer)', 
              fontsize=14, pad=20)
    plt.xlabel('Global Cluster ID', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'diagnostic_difference_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save the data
    diagnostic_cluster_props.to_csv(Path(output_dir) / 'diagnostic_composition_matrix.csv')
    difference.to_csv(Path(output_dir) / 'diagnostic_difference_matrix.csv')
    
    print(f"Diagnostic composition heatmaps saved ({len(diagnostic_cluster_props.columns)} clusters)")
    
    return diagnostic_cluster_props, difference

def save_results(df, univariate_results, multivariate_results, crosstab_data, output_dir, args):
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
        
        # Combinations if available
        if multivariate_results['combinations'] is not None:
            multivariate_results['combinations'].to_csv(
                output_path / 'cluster_combinations.csv', index=False)
            
            multivariate_summary = {
                'logistic_regression_auc': float(multivariate_results['logistic_regression']['auc_score']),
                'large_clusters_count': len(multivariate_results['large_clusters']),
                'large_clusters': multivariate_results['large_clusters'],
                'combinations_tested': len(multivariate_results['combinations']),
                'significant_combinations': int(multivariate_results['combinations']['significant'].sum()),
                'significant_combinations_bonferroni': int(multivariate_results['combinations']['significant_bonferroni'].sum())
            }
    
    # Save cross-tabulation data
    if crosstab_data is not None:
        crosstab_data[0].to_csv(output_path / 'cluster_proportions_by_diagnosis.csv')
        crosstab_data[1].to_csv(output_path / 'diagnosis_proportions_by_cluster.csv')
    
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
        print(f"  • volcano_plot_univariate.png - Volcano plot")
        print(f"  • odds_ratio_forest_plot.png - Forest plot")
    if args.multivariate:
        print(f"  • multivariate_coefficients.csv - Logistic regression coefficients")
        print(f"  • multivariate_coefficients.png - Coefficient plot")
        if multivariate_results and multivariate_results['combinations'] is not None:
            print(f"  • cluster_combinations.csv - Combination analysis")
            print(f"  • cluster_combinations_by_effect_size.png - Combination plot (Odds Ratios)")
            print(f"  • cluster_combinations_by_pvalue.png - Combination plot (p-values)")
    print(f"  • cluster_proportions_by_diagnosis.csv/png - Proportion analysis")
    print(f"  • diagnosis_proportions_by_cluster.csv/png - Inverse proportion analysis")
    print(f"  • slide_composition_heatmap.png - Slide composition heatmap")
    print(f"  • slide_composition_matrix.csv - Slide composition data")
    print(f"  • diagnostic_composition_heatmap.png - Diagnostic composition heatmap")
    print(f"  • diagnostic_difference_heatmap.png - Diagnostic difference heatmap")
    print(f"  • diagnostic_composition_matrix.csv - Diagnostic composition data")
    print(f"  • diagnostic_difference_matrix.csv - Diagnostic difference data")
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
                       help='Perform multivariate analysis (logistic regression + combinations)')
    parser.add_argument('--alpha', type=float, default=0.05, 
                       help='Significance level (default: 0.05)')
    parser.add_argument('--min-cluster-size', type=int, default=1000, 
                       help='Minimum cluster size for multivariate analysis (default: 1000)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.univariate and not args.multivariate:
        print("Error: Must specify at least one analysis type (--univariate or --multivariate)")
        sys.exit(1)
    
    print("Diagnosis Statistics Analysis")
    print(f"Clustering results: {args.clustering_results}")
    print(f"Output directory: {args.output_dir}")
    print(f"Analyses: {'Univariate ' if args.univariate else ''}{'Multivariate' if args.multivariate else ''}")
    print(f"Significance level: {args.alpha}")
    if args.multivariate:
        print(f"Minimum cluster size for multivariate: {args.min_cluster_size}")
    
    # Load data
    df = load_clustering_results(args.clustering_results)
    
    # Initialize results
    univariate_results = None
    multivariate_results = None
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
    
    # Save results
    save_results(df, univariate_results, multivariate_results, crosstab_data, args.output_dir, args)
    
    print(f"\nAnalysis completed! Results saved to: {args.output_dir}")

if __name__ == "__main__":
    main()
