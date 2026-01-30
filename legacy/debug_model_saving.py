#!/usr/bin/env python3
"""
Debug Model Saving Issue

Check if the model saving section is being reached in the diagnosis stats script
and identify what might be preventing the model from being saved.
"""

import sys
import subprocess
import re
from pathlib import Path

def run_diagnosis_stats_with_debug():
    """Run the diagnosis stats script and capture all output to check for model saving messages"""
    
    print("🔍 DEBUGGING MODEL SAVING ISSUE")
    print("="*60)
    
    # Check if we have the required files
    clustering_results = "global_clustering_results/final_clusters.csv"
    if not Path(clustering_results).exists():
        print(f"❌ Clustering results file not found: {clustering_results}")
        print("Available files in global_clustering_results/:")
        try:
            for f in Path("global_clustering_results").glob("*.csv"):
                print(f"  • {f}")
        except:
            print("  Directory not found")
        return False
    
    output_dir = "./debug_diagnosis_stats"
    
    # Run the diagnosis stats script with multivariate analysis
    cmd = [
        sys.executable, "08_diagnosis_stats.py",
        "--clustering-results", clustering_results,
        "--output-dir", output_dir,
        "--multivariate",
        "--min-cluster-size", "2000"
    ]
    
    print(f"Running command: {' '.join(cmd)}")
    print("-" * 60)
    
    try:
        # Run and capture all output
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1800  # 30 minutes timeout
        )
        
        print("STDOUT:")
        print(result.stdout)
        print("\nSTDERR:")
        print(result.stderr)
        print(f"\nReturn code: {result.returncode}")
        
        # Check for specific model saving messages
        output_text = result.stdout + result.stderr
        
        print("\n" + "="*60)
        print("DEBUGGING ANALYSIS")
        print("="*60)
        
        # Check if SHAP analysis started
        if "Performing SHAP analysis at the slide level" in output_text:
            print("✅ SHAP analysis started")
        else:
            print("❌ SHAP analysis never started")
            return False
        
        # Check if model training succeeded
        if "XGBoost trained successfully" in output_text:
            print("✅ XGBoost model training succeeded")
        else:
            print("❌ XGBoost model training failed or didn't reach that point")
        
        # Check if model saving was attempted
        if "Saving XGBoost model for spatial analysis" in output_text:
            print("✅ Model saving was attempted")
            
            # Check if it succeeded
            if "Model saved to:" in output_text:
                print("✅ Model saving succeeded")
                
                # Extract the path
                model_path_match = re.search(r"Model saved to: (.+)", output_text)
                if model_path_match:
                    model_path = model_path_match.group(1)
                    print(f"Model path: {model_path}")
                    
                    # Check if file actually exists
                    if Path(model_path).exists():
                        print("✅ Model file exists on disk")
                        file_size = Path(model_path).stat().st_size
                        print(f"Model file size: {file_size / 1024:.1f} KB")
                    else:
                        print("❌ Model file does not exist on disk")
                        
            elif "Warning: Could not save model:" in output_text:
                print("❌ Model saving failed")
                # Extract the error message
                error_match = re.search(r"Warning: Could not save model: (.+)", output_text)
                if error_match:
                    error_msg = error_match.group(1)
                    print(f"Error: {error_msg}")
            else:
                print("⚠️ Model saving status unclear")
        else:
            print("❌ Model saving was never attempted")
            print("This suggests the SHAP analysis function returned early or failed")
        
        # Check for any exceptions in SHAP analysis
        shap_errors = re.findall(r"Error .+SHAP.+: (.+)", output_text)
        if shap_errors:
            print("⚠️ SHAP-related errors found:")
            for error in shap_errors:
                print(f"  • {error}")
        
        # Check output directory
        output_path = Path(output_dir)
        if output_path.exists():
            print(f"\n📁 Output directory contents:")
            for f in output_path.iterdir():
                if f.is_file():
                    print(f"  • {f.name} ({f.stat().st_size / 1024:.1f} KB)")
            
            # Specifically check for model file
            model_file = output_path / "slide_level_model.joblib"
            if model_file.exists():
                print(f"✅ Model file found: {model_file} ({model_file.stat().st_size / 1024:.1f} KB)")
            else:
                print("❌ Model file not found in output directory")
        else:
            print("❌ Output directory not created")
        
        return result.returncode == 0
        
    except subprocess.TimeoutExpired:
        print("❌ Script timed out after 30 minutes")
        return False
    except Exception as e:
        print(f"❌ Error running script: {e}")
        return False

def main():
    print("Debug script for model saving issue")
    print("This will run the diagnosis stats script and analyze the output")
    print()
    
    success = run_diagnosis_stats_with_debug()
    
    if success:
        print("\n🎉 Script completed successfully")
    else:
        print("\n⚠️ Script had issues - check the analysis above")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
