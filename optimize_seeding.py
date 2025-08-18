#!/usr/bin/env python3
"""
Automatic Parameter Optimization for seedCluster Validation
Tests multiple parameter combinations to find optimal validation scores
"""

import subprocess
import json
import time
from pathlib import Path
import pandas as pd
from itertools import product

def run_clustering_with_params(phase1_dir, output_base_dir, params):
    """Run clustering with specific parameters and return validation score"""
    
    # Create unique output directory
    param_str = f"res{params['resolution']}_k{params['k_neighbors']}_tf{params['test_fraction']}_pca{params['pca_components']}"
    output_dir = Path(output_base_dir) / f"optimization_{param_str}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Build command
    cmd = [
        "python", "lambda_KNNLeiden_clustering_global.py",
        "--phase1-dir", str(phase1_dir),
        "--crude-resolutions", str(params['resolution']),
        "--k-neighbors", str(params['k_neighbors']),
        "--validation-test-fraction", str(params['test_fraction']),
        "--validation-pca-components", str(params['pca_components']),
        "--skip-lisi-optimization",
        "--skip-high-resolution", 
        "--seed-cluster-validation",
        "--seed-cluster-methods", "euclidean",
        "--gpu-mode",
        "--skip-visualizations",  # Skip viz for speed
        "--output-dir", str(output_dir)
    ]
    
    print(f"\n🧪 Testing parameters: {param_str}")
    print(f"   Resolution: {params['resolution']}")
    print(f"   K-neighbors: {params['k_neighbors']}")
    print(f"   Test fraction: {params['test_fraction']}")
    print(f"   PCA components: {params['pca_components']}")
    
    start_time = time.time()
    
    try:
        # Run clustering
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)  # 1h timeout
        
        if result.returncode == 0:
            # Parse validation score from output
            validation_score = parse_validation_score(result.stdout)
            n_clusters = parse_cluster_count(result.stdout)
            
            elapsed_time = time.time() - start_time
            
            print(f"   ✅ Success! Validation: {validation_score:.3f}, Clusters: {n_clusters}, Time: {elapsed_time:.1f}s")
            
            return {
                'success': True,
                'validation_score': validation_score,
                'n_clusters': n_clusters,
                'elapsed_time': elapsed_time,
                'output_dir': str(output_dir),
                'stdout_sample': result.stdout[-500:] if len(result.stdout) > 500 else result.stdout
            }
        else:
            print(f"   ❌ Failed with return code {result.returncode}")
            print(f"   STDOUT: {result.stdout[-500:] if result.stdout else 'No stdout'}")
            print(f"   STDERR: {result.stderr[-500:] if result.stderr else 'No stderr'}")
            return {
                'success': False,
                'error': result.stderr,
                'stdout': result.stdout,
                'elapsed_time': time.time() - start_time
            }
            
    except subprocess.TimeoutExpired:
        print(f"   ⏱️  Timeout after 1 hour")
        return {
            'success': False,
            'error': 'Timeout',
            'elapsed_time': 3600
        }
    except Exception as e:
        print(f"   ❌ Exception: {e}")
        return {
            'success': False,
            'error': str(e),
            'elapsed_time': time.time() - start_time
        }

def parse_validation_score(stdout):
    """Extract validation score from stdout"""
    lines = stdout.split('\n')
    
    # Look for euclidean method first, then find accuracy in next few lines
    euclidean_found = False
    for i, line in enumerate(lines):
        if 'Testing method: euclidean' in line:
            euclidean_found = True
            # Look for accuracy in next 5 lines
            for j in range(i+1, min(i+6, len(lines))):
                if 'Accuracy:' in lines[j]:
                    # Extract pattern like "Accuracy: 0.637 (63.7%)"
                    try:
                        parts = lines[j].split('Accuracy:')[1].strip().split('(')[0].strip()
                        return float(parts)
                    except:
                        continue
    
    # Fallback: look for any accuracy line
    for line in lines:
        if 'Accuracy:' in line:
            try:
                parts = line.split('Accuracy:')[1].strip().split('(')[0].strip()
                return float(parts)
            except:
                continue
    
    return 0.0

def parse_cluster_count(stdout):
    """Extract cluster count from stdout"""
    for line in stdout.split('\n'):
        if 'Global clusters found:' in line:
            try:
                # Extract number from "Global clusters found: 123"
                count_str = line.split(':')[1].strip().replace(',', '')
                return int(count_str)
            except:
                continue
    return 0

def main():
    """Main optimization routine"""
    
    print("🎯 AUTOMATIC PARAMETER OPTIMIZATION FOR SEEDCLUSTER VALIDATION")
    print("="*70)
    
    # Configuration
    phase1_dir = "./output/phase1_results"  # Fixed path
    output_base_dir = "parameter_optimization_results"
    
    # Parameter ranges to test
    parameter_grid = {
        'resolution': [0.15, 0.2, 0.25, 0.3],  # Lower resolutions = fewer clusters
        'k_neighbors': [15, 20, 25, 30],        # Neighbors for graph construction
        'test_fraction': [0.1, 0.15, 0.2],      # Validation test fraction
        'pca_components': [30, 50, 100]         # PCA dimensionality
    }
    
    print(f"📊 Parameter grid:")
    for param, values in parameter_grid.items():
        print(f"   {param}: {values}")
    
    # Generate all combinations
    param_combinations = list(product(*parameter_grid.values()))
    param_names = list(parameter_grid.keys())
    
    print(f"\n🧪 Total combinations to test: {len(param_combinations)}")
    estimated_time = len(param_combinations) * 5  # Estimate 5 min per test
    print(f"⏱️  Estimated total time: {estimated_time:.0f} minutes ({estimated_time/60:.1f} hours)")
    
    input("\nPress Enter to start optimization...")
    
    # Run all combinations
    results = []
    best_score = 0.0
    best_params = None
    
    for i, param_values in enumerate(param_combinations, 1):
        params = dict(zip(param_names, param_values))
        
        print(f"\n{'='*70}")
        print(f"🧪 Test {i}/{len(param_combinations)}")
        
        result = run_clustering_with_params(phase1_dir, output_base_dir, params)
        result.update(params)  # Add parameters to result
        result['test_id'] = i
        
        results.append(result)
        
        # Track best result
        if result['success'] and result.get('validation_score', 0) > best_score:
            best_score = result['validation_score']
            best_params = params.copy()
            print(f"   🏆 NEW BEST SCORE: {best_score:.3f}")
        
        # Save intermediate results
        results_df = pd.DataFrame(results)
        results_df.to_csv(f"{output_base_dir}/optimization_results_partial.csv", index=False)
        
        # Progress update
        completed = i
        remaining = len(param_combinations) - i
        avg_time = sum(r.get('elapsed_time', 0) for r in results) / len(results)
        eta_minutes = remaining * avg_time / 60
        
        print(f"📊 Progress: {completed}/{len(param_combinations)} ({completed/len(param_combinations)*100:.1f}%)")
        print(f"⏱️  ETA: {eta_minutes:.1f} minutes")
        print(f"🏆 Current best: {best_score:.3f}")
    
    # Final analysis
    print("\n" + "="*70)
    print("🎯 OPTIMIZATION COMPLETED!")
    print("="*70)
    
    # Save final results
    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{output_base_dir}/optimization_results_final.csv", index=False)
    
    # Filter successful runs
    successful_results = results_df[results_df['success'] == True].copy()
    
    if len(successful_results) > 0:
        # Sort by validation score
        successful_results = successful_results.sort_values('validation_score', ascending=False)
        
        print(f"✅ Successful runs: {len(successful_results)}/{len(results)}")
        print(f"🏆 Best validation score: {successful_results.iloc[0]['validation_score']:.3f}")
        
        print(f"\n🥇 TOP 5 PARAMETER COMBINATIONS:")
        for i, (_, row) in enumerate(successful_results.head(5).iterrows()):
            print(f"   #{i+1}: Score={row['validation_score']:.3f}, "
                  f"Res={row['resolution']}, K={row['k_neighbors']}, "
                  f"TF={row['test_fraction']}, PCA={row['pca_components']}, "
                  f"Clusters={row['n_clusters']}")
        
        # Best parameters
        best_row = successful_results.iloc[0]
        print(f"\n🎯 RECOMMENDED COMMAND:")
        print(f"python lambda_KNNLeiden_clustering_global.py \\")
        print(f"    --phase1-dir ./output/phase1_results \\")
        print(f"    --crude-resolutions {best_row['resolution']} \\")
        print(f"    --k-neighbors {best_row['k_neighbors']} \\")
        print(f"    --validation-test-fraction {best_row['test_fraction']} \\")
        print(f"    --validation-pca-components {best_row['pca_components']} \\")
        print(f"    --skip-lisi-optimization \\")
        print(f"    --skip-high-resolution \\")
        print(f"    --seed-cluster-validation \\")
        print(f"    --seed-cluster-methods euclidean \\")
        print(f"    --gpu-mode \\")
        print(f"    --output-dir final_optimized_results")
        
        # Analysis insights
        print(f"\n📊 PARAMETER ANALYSIS:")
        
        # Resolution analysis
        res_analysis = successful_results.groupby('resolution')['validation_score'].agg(['mean', 'max', 'count'])
        print(f"   📈 Resolution impact:")
        for res, stats in res_analysis.iterrows():
            print(f"      {res}: avg={stats['mean']:.3f}, max={stats['max']:.3f}, n={stats['count']}")
        
        # K-neighbors analysis  
        k_analysis = successful_results.groupby('k_neighbors')['validation_score'].agg(['mean', 'max', 'count'])
        print(f"   🔗 K-neighbors impact:")
        for k, stats in k_analysis.iterrows():
            print(f"      {k}: avg={stats['mean']:.3f}, max={stats['max']:.3f}, n={stats['count']}")
        
        # Save analysis
        with open(f"{output_base_dir}/optimization_summary.json", 'w') as f:
            json.dump({
                'best_score': float(best_row['validation_score']),
                'best_parameters': {
                    'resolution': float(best_row['resolution']),
                    'k_neighbors': int(best_row['k_neighbors']),
                    'test_fraction': float(best_row['test_fraction']),
                    'pca_components': int(best_row['pca_components'])
                },
                'total_tests': len(results),
                'successful_tests': len(successful_results),
                'success_rate': len(successful_results) / len(results)
            }, f, indent=2)
        
    else:
        print(f"❌ No successful runs!")
    
    print(f"\n📁 Results saved in: {output_base_dir}/")

if __name__ == "__main__":
    main()
