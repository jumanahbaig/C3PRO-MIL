#!/usr/bin/env python3
"""
Test Model Saving Functionality

Quick test script to verify that the XGBoost model saving works correctly
in the diagnosis stats pipeline.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import tempfile
import sys
import time

# Test XGBoost and SHAP availability
try:
    import xgboost
    import shap
    print("✅ XGBoost and SHAP available")
except ImportError as e:
    print(f"❌ Missing dependencies: {e}")
    sys.exit(1)

def create_test_data():
    """Create synthetic test data similar to clustering results"""
    print("Creating synthetic test data...")
    
    np.random.seed(42)
    
    # Create synthetic slide-level data
    n_slides = 20
    n_clusters = 10
    
    data = []
    for slide_idx in range(n_slides):
        slide_name = f"test_slide_{slide_idx:03d}"
        diagnosis = 'cancer' if slide_idx < 10 else 'no_cancer'
        
        # Create cluster proportions for this slide
        proportions = np.random.dirichlet(np.ones(n_clusters) * 2)  # More realistic proportions
        
        for cluster_id in range(n_clusters):
            # Add some tiles for this cluster
            n_tiles = int(proportions[cluster_id] * 1000) + 10  # At least 10 tiles per cluster
            for tile_idx in range(n_tiles):
                data.append({
                    'slide_name': slide_name,
                    'global_cluster_id': cluster_id,
                    'diagnostic': diagnosis,
                    'tile_filename': f'cell_{tile_idx}_{slide_idx}_{cluster_id}.jpg'
                })
    
    df = pd.DataFrame(data)
    print(f"Created test data: {len(df)} tiles, {n_slides} slides, {n_clusters} clusters")
    print(f"Diagnosis distribution: {df['diagnostic'].value_counts().to_dict()}")
    
    return df

def test_model_training_and_saving():
    """Test the model training and saving process"""
    print("\n" + "="*60)
    print("TESTING MODEL TRAINING AND SAVING")
    print("="*60)
    
    # Create test data
    df = create_test_data()
    
    # Extract diagnostic categories (similar to the main script)
    df['diagnostic_category'] = df['diagnostic'].apply(
        lambda x: 'cancer' if 'cancer' in str(x).lower() else 'no_cancer'
    )
    
    # Aggregate to slide level (similar to SHAP analysis)
    print("\nAggregating to slide level...")
    slide_level_counts = df.pivot_table(
        index='slide_name',
        columns='global_cluster_id', 
        aggfunc='size', 
        fill_value=0
    )
    
    # Convert to proportions
    slide_level_proportions = slide_level_counts.div(slide_level_counts.sum(axis=1), axis=0)
    slide_level_proportions.columns = [f"Cluster_{int(col)}" for col in slide_level_proportions.columns]
    
    print(f"Slide-level features: {slide_level_proportions.shape}")
    
    # Get slide diagnostics
    slide_diagnostics = df.groupby('slide_name')['diagnostic_category'].first()
    
    # Debug: Check slide diagnostics
    print(f"Slide diagnostics distribution: {slide_diagnostics.value_counts().to_dict()}")
    
    # Prepare features and target
    X_slides = slide_level_proportions
    y_slides = (slide_diagnostics[X_slides.index] == 'cancer').astype(int)
    
    # Debug: Check target distribution
    print(f"Target values: {np.unique(y_slides, return_counts=True)}")
    
    # Fix: Ensure we have both classes
    if len(np.unique(y_slides)) < 2:
        print("⚠️ Warning: Only one class found, fixing test data...")
        # Manually set half the slides to each class
        y_slides[:len(y_slides)//2] = 0  # no_cancer
        y_slides[len(y_slides)//2:] = 1  # cancer
        print(f"Fixed target distribution: {np.unique(y_slides, return_counts=True)}")
    
    print(f"Training data: {X_slides.shape[0]} slides, {X_slides.shape[1]} features")
    print(f"Target distribution: {y_slides.sum()} cancer, {(~y_slides.astype(bool)).sum()} no_cancer")
    
    # Train XGBoost model (simplified version)
    print("\nTraining XGBoost model...")
    try:
        model = xgboost.XGBClassifier(
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42,
            n_estimators=50,  # Reduced for quick test
            max_depth=3,
            learning_rate=0.1
        )
        
        model.fit(X_slides, y_slides)
        print("✅ Model training successful")
        
        # Test prediction
        y_pred_proba = model.predict_proba(X_slides)[:, 1]
        print(f"Predictions range: [{y_pred_proba.min():.3f}, {y_pred_proba.max():.3f}]")
        
    except Exception as e:
        print(f"❌ Model training failed: {e}")
        return False
    
    # Test model saving
    print("\nTesting model saving...")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        model_save_path = temp_path / 'test_slide_level_model.joblib'
        
        try:
            # Create model data (same structure as main script)
            model_data = {
                'model': model,
                'feature_names': model.get_booster().feature_names,
                'slide_proportions_example': slide_level_proportions.head(),
                'training_info': {
                    'n_slides_train': len(X_slides),
                    'n_slides_test': 0,
                    'auc_score': 0.75,  # Dummy value
                    'model_params': model.get_params(),
                    'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
                }
            }
            
            # Save model
            joblib.dump(model_data, model_save_path)
            print(f"✅ Model saved to: {model_save_path}")
            print(f"File size: {model_save_path.stat().st_size / 1024:.1f} KB")
            
            # Test loading
            loaded_data = joblib.load(model_save_path)
            print("✅ Model loading successful")
            
            # Verify loaded model
            loaded_model = loaded_data['model']
            loaded_features = loaded_data['feature_names']
            
            print(f"Loaded model type: {type(loaded_model)}")
            print(f"Loaded features: {len(loaded_features)}")
            print(f"Feature names match: {loaded_features == model.get_booster().feature_names}")
            
            # Test prediction with loaded model
            y_pred_loaded = loaded_model.predict_proba(X_slides)[:, 1]
            predictions_match = np.allclose(y_pred_proba, y_pred_loaded)
            print(f"Predictions match: {predictions_match}")
            
            if predictions_match:
                print("✅ Model saving and loading test PASSED")
                return True
            else:
                print("❌ Model predictions don't match after loading")
                return False
                
        except Exception as e:
            print(f"❌ Model saving failed: {e}")
            import traceback
            traceback.print_exc()
            return False

def test_shap_functionality():
    """Test SHAP explainer creation"""
    print("\n" + "="*60)
    print("TESTING SHAP FUNCTIONALITY")
    print("="*60)
    
    # Create simple test model
    df = create_test_data()
    df['diagnostic_category'] = df['diagnostic'].apply(
        lambda x: 'cancer' if 'cancer' in str(x).lower() else 'no_cancer'
    )
    
    slide_level_counts = df.pivot_table(
        index='slide_name',
        columns='global_cluster_id', 
        aggfunc='size', 
        fill_value=0
    )
    slide_level_proportions = slide_level_counts.div(slide_level_counts.sum(axis=1), axis=0)
    slide_level_proportions.columns = [f"Cluster_{int(col)}" for col in slide_level_proportions.columns]
    
    slide_diagnostics = df.groupby('slide_name')['diagnostic_category'].first()
    X_slides = slide_level_proportions
    y_slides = (slide_diagnostics[X_slides.index] == 'cancer').astype(int)
    
    # Fix: Ensure we have both classes for SHAP test too
    if len(np.unique(y_slides)) < 2:
        y_slides[:len(y_slides)//2] = 0  # no_cancer
        y_slides[len(y_slides)//2:] = 1  # cancer
    
    # Train model
    model = xgboost.XGBClassifier(
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42,
        n_estimators=20,
        max_depth=3
    )
    model.fit(X_slides, y_slides)
    
    try:
        # Test SHAP explainer
        print("Creating SHAP explainer...")
        explainer = shap.TreeExplainer(model)
        print("✅ SHAP TreeExplainer created successfully")
        
        # Test SHAP values computation
        print("Computing SHAP values...")
        shap_values = explainer(X_slides)
        print(f"✅ SHAP values computed: shape {shap_values.values.shape}")
        print(f"SHAP values range: [{shap_values.values.min():.4f}, {shap_values.values.max():.4f}]")
        
        return True
        
    except Exception as e:
        print(f"❌ SHAP functionality failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("🧪 TESTING MODEL SAVING FUNCTIONALITY")
    print("="*60)
    
    # Test 1: Model training and saving
    test1_passed = test_model_training_and_saving()
    
    # Test 2: SHAP functionality
    test2_passed = test_shap_functionality()
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    print(f"Model saving test: {'✅ PASSED' if test1_passed else '❌ FAILED'}")
    print(f"SHAP functionality test: {'✅ PASSED' if test2_passed else '❌ FAILED'}")
    
    if test1_passed and test2_passed:
        print("\n🎉 ALL TESTS PASSED - Model saving should work in the main script!")
        print("\nNext steps:")
        print("1. Check if the main script reached the model saving section")
        print("2. Verify the output directory exists and is writable")
        print("3. Look for any error messages in the SHAP analysis section")
    else:
        print("\n⚠️ SOME TESTS FAILED - Check the error messages above")
        
    return test1_passed and test2_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
