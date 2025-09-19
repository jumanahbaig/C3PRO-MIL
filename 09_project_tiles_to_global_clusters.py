#!/usr/bin/env python3
"""
Project Non-Sampled Tiles to Global Clusters

This script projects all non-sampled tiles from per-slide clustering results
into the global clustering space using three different methods:

1. BRUTE: Simple cluster-to-cluster majority mapping
2. KNN: K-Nearest Neighbors classification  
3. MLP: Multi-Layer Perceptron neural network

Key Features:
- Three projection methods with different trade-offs
- GPU acceleration for neural networks
- Memory-efficient streaming processing
- Comprehensive evaluation metrics
- Test mode for quick validation
- Optional smart sampling for large-scale visualization (default: show all points)
- Optimized point rendering for better readability
- Output compatible with diagnosis statistics analysis (08_diagnosis_stats.py)

Workflow:
1. Load global clustering results and sampled tiles
2. Choose projection method (brute/knn/mlp)
3. Train classifier (if applicable) on sampled tiles
4. Stream through per-slide CSV files to load all original tiles
5. Project tiles using selected method
6. Measure assignment confidence and performance metrics
7. Save complete projection results

Usage:
    # Brute cluster-to-cluster mapping (fastest, least accurate)
    python 09_project_tiles_to_global_clusters.py \
        --phase1-dir phase1_results \
        --global-results global_clustering_results \
        --features-dir path/to/original/csvs \
        --method brute

    # KNN classification (balanced speed/accuracy)
    python 09_project_tiles_to_global_clusters.py \
        --phase1-dir phase1_results \
        --global-results global_clustering_results \
        --features-dir path/to/original/csvs \
        --method knn \
        --knn-neighbors 15

    # MLP neural network (slowest, most accurate)
    python 09_project_tiles_to_global_clusters.py \
        --phase1-dir phase1_results \
        --global-results global_clustering_results \
        --features-dir path/to/original/csvs \
        --method mlp \
        --gpu-mode

    # Test mode (5 slides only)
    python 09_project_tiles_to_global_clusters.py \
        --phase1-dir phase1_results \
        --global-results global_clustering_results \
        --features-dir path/to/original/csvs \
        --method mlp \
        --test-mode \
        --gpu-mode

    # Default: Show all points (no sampling)
    python 09_project_tiles_to_global_clusters.py \
        --phase1-dir phase1_results \
        --global-results global_clustering_results \
        --features-dir path/to/original/csvs \
        --method mlp \
        --gpu-mode

    # Large-scale visualization with custom sampling (for 27M+ tiles)
    python 09_project_tiles_to_global_clusters.py \
        --phase1-dir phase1_results \
        --global-results global_clustering_results \
        --features-dir path/to/original/csvs \
        --method mlp \
        --max-visualization-points 1000000 \
        --min-points-per-cluster 200 \
        --gpu-mode

    # Follow-up diagnostic analysis (compatible output)
    python 08_diagnosis_stats.py \
        --clustering-results tile_projection_results/projected_tiles.csv \
        --output-dir diagnosis_stats_projected \
        --univariate --multivariate

Dependencies:
    pip install numpy pandas scikit-learn tqdm
    pip install torch torchvision  # For MLP method
    pip install cupy-cuda12x cuml  # For GPU acceleration (optional)
    pip install scanpy umap-learn matplotlib  # For UMAP visualization
    pip install glasbey  # For optimal color palettes (optional)
"""

import numpy as np
import pandas as pd
import sys
import time
import json
import argparse
from pathlib import Path
import warnings
import os
import gc
from collections import defaultdict
import re
from tqdm import tqdm
warnings.filterwarnings("ignore")

# Core ML libraries
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# Neural network libraries
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# GPU acceleration (optional)
try:
    import cupy as cp
    from cuml.neighbors import KNeighborsClassifier as cuKNeighborsClassifier
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

# Visualization libraries
import matplotlib.pyplot as plt
try:
    import scanpy as sc
    from umap import UMAP
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False

# Optimal color palettes (optional)
try:
    import glasbey
    GLASBEY_AVAILABLE = True
except ImportError:
    GLASBEY_AVAILABLE = False

# Plotly for interactive 3D visualization (optional)
try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# Matplotlib 3D (optional)
try:
    from mpl_toolkits.mplot3d import Axes3D
    MATPLOTLIB_3D_AVAILABLE = True
except ImportError:
    MATPLOTLIB_3D_AVAILABLE = False

class GPUMemoryManager:
    @staticmethod
    def cleanup_gpu_memory():
        if GPU_AVAILABLE:
            try:
                cp.get_default_memory_pool().free_all_blocks()
                cp.cuda.runtime.deviceSynchronize()
                gc.collect()
            except:
                pass
        
        if TORCH_AVAILABLE:
            try:
                torch.cuda.empty_cache()
                gc.collect()
            except:
                pass

def create_optimal_cluster_palette(n_clusters):
    """Create optimal color palette for cluster visualization"""
    
    if GLASBEY_AVAILABLE and n_clusters > 10:
        print(f"Generating optimized Glasbey palette for {n_clusters} clusters...")
        try:
            # Generate optimal palette with glasbey
            custom_palette = glasbey.create_palette(palette_size=n_clusters)
            
            # Convert to hex format for scanpy
            hex_palette = []
            for color in custom_palette:
                if isinstance(color, str) and color.startswith('#'):
                    # Color is already in hex format
                    hex_palette.append(color)
                elif isinstance(color, (list, tuple)) and len(color) >= 3:
                    # Color is [r, g, b] or (r, g, b) - assume values are 0-1 range
                    r, g, b = color[0], color[1], color[2]
                    # Handle both 0-1 and 0-255 ranges
                    if max(r, g, b) <= 1.0:
                        hex_color = '#%02x%02x%02x' % (int(r*255), int(g*255), int(b*255))
                    else:
                        hex_color = '#%02x%02x%02x' % (int(r), int(g), int(b))
                    hex_palette.append(hex_color)
                elif hasattr(color, '__iter__') and len(color) >= 3:
                    # Handle numpy arrays or other iterable formats
                    color_list = list(color)
                    r, g, b = color_list[0], color_list[1], color_list[2]
                    # Handle both 0-1 and 0-255 ranges
                    if max(r, g, b) <= 1.0:
                        hex_color = '#%02x%02x%02x' % (int(r*255), int(g*255), int(b*255))
                    else:
                        hex_color = '#%02x%02x%02x' % (int(r), int(g), int(b))
                    hex_palette.append(hex_color)
                else:
                    # Fallback to a default color
                    hex_palette.append('#808080')
            
            return hex_palette
            
        except Exception as e:
            print(f"Glasbey palette generation failed: {e}")
            return None
    else:
        return None

class MLPClassifier(nn.Module):
    """Multi-Layer Perceptron for tile classification - Deeper Architecture"""
    
    def __init__(self, input_dim, num_classes, hidden1=1024, hidden2=512, hidden3=256, dropout=0.3):
        super(MLPClassifier, self).__init__()
        
        # Deeper architecture: input → 1024 → 512 → 256 → output
        self.network = nn.Sequential(
            # First layer: input → 1024
            nn.Linear(input_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            # Second layer: 1024 → 512
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(),
            nn.Dropout(dropout + 0.1),  # Slightly higher dropout
            
            # Third layer: 512 → 256
            nn.Linear(hidden2, hidden3),
            nn.BatchNorm1d(hidden3),
            nn.ReLU(),
            nn.Dropout(dropout + 0.2),  # Even higher dropout
            
            # Output layer: 256 → num_classes
            nn.Linear(hidden3, num_classes)
        )
    
    def forward(self, x):
        return self.network(x)

def extract_diagnostic_category(diagnostic_name):
    """Extract diagnostic category from diagnostic name"""
    if diagnostic_name.startswith('Cancer'):
        return 'Cancer'
    elif diagnostic_name.startswith('NoCancer'):
        return 'NoCancer'
    else:
        return 'Unknown'

def extract_diagnostic_subtype(diagnostic_name):
    """Extract diagnostic subtype from diagnostic name"""
    match = re.search(r'(\d+)$', diagnostic_name)
    return match.group(1) if match else 'Unknown'

def load_global_clustering_results(global_results_dir):
    """Load global clustering results"""
    
    print("Loading global clustering results...")
    global_results_path = Path(global_results_dir)
    
    # Load final clusters CSV
    final_clusters_file = global_results_path / 'final_clusters.csv'
    if not final_clusters_file.exists():
        print(f"Error: Global clustering results not found: {final_clusters_file}")
        sys.exit(1)
    
    global_df = pd.read_csv(final_clusters_file)
    print(f"Loaded {len(global_df):,} globally clustered tiles")
    
    # Check required columns
    required_cols = ['global_cluster_id', 'slide_name', 'phase1_cluster_id']
    missing_cols = [col for col in required_cols if col not in global_df.columns]
    if missing_cols:
        print(f"Error: Missing columns in global results: {missing_cols}")
        sys.exit(1)
    
    # Load cluster mapping for confidence calculation
    cluster_mapping_file = global_results_path / 'cluster_mapping.csv'
    cluster_mapping = None
    if cluster_mapping_file.exists():
        cluster_mapping = pd.read_csv(cluster_mapping_file)
        print(f"Loaded cluster mapping: {len(cluster_mapping)} local→global mappings")
    
    return global_df, cluster_mapping

def load_sampled_tiles_features(global_df, phase1_dir):
    """Load features for all sampled tiles used in global clustering"""
    
    print("Loading sampled tile features for training...")
    phase1_path = Path(phase1_dir)
    
    all_features = []
    all_labels = []
    all_metadata = []
    
    # Group by slide and phase1 cluster
    groups = global_df.groupby(['slide_name', 'phase1_cluster_id'])
    
    for (slide_name, phase1_cluster_id), group in tqdm(groups, desc="Loading sampled features"):
        # Load cluster data
        cluster_dir = phase1_path / slide_name / f"cluster_{phase1_cluster_id:03d}"
        cluster_npz = cluster_dir / 'cluster_data.npz'
        
        if cluster_npz.exists():
            try:
                cluster_data = np.load(cluster_npz, allow_pickle=True)
                features = cluster_data['features']
                
                # Get global cluster labels for these tiles
                global_labels = group['global_cluster_id'].values
                
                # Ensure we have the right number of labels
                if len(features) == len(global_labels):
                    all_features.append(features)
                    all_labels.extend(global_labels)
                    
                    # Add metadata
                    for i in range(len(features)):
                        all_metadata.append({
                            'slide_name': slide_name,
                            'phase1_cluster_id': phase1_cluster_id,
                            'global_cluster_id': global_labels[i]
                        })
                else:
                    print(f"Warning: Feature/label mismatch in {slide_name}/cluster_{phase1_cluster_id}")
                    
            except Exception as e:
                print(f"Warning: Failed to load {cluster_npz}: {e}")
                continue
    
    if all_features:
        combined_features = np.vstack(all_features)
        combined_labels = np.array(all_labels)
        combined_metadata = pd.DataFrame(all_metadata)
        
        print(f"Loaded training data: {len(combined_features):,} tiles, {len(np.unique(combined_labels))} global clusters")
        return combined_features, combined_labels, combined_metadata
    else:
        print("Error: No training features loaded")
        sys.exit(1)

def create_brute_mapping(cluster_mapping):
    """Create brute force cluster-to-cluster mapping"""
    
    print("Creating brute cluster-to-cluster mapping...")
    
    if cluster_mapping is None:
        print("Error: Cluster mapping required for brute method")
        sys.exit(1)
    
    # Create simple mapping: phase1_cluster -> primary_global_cluster
    brute_map = {}
    
    for _, row in cluster_mapping.iterrows():
        slide_name = row['slide_name']
        phase1_cluster_id = row['phase1_cluster_id']
        primary_global_cluster_id = row['primary_global_cluster_id']
        confidence = row['assignment_confidence']
        
        key = (slide_name, phase1_cluster_id)
        brute_map[key] = {
            'global_cluster_id': primary_global_cluster_id,
            'confidence': confidence
        }
    
    print(f"Created brute mapping for {len(brute_map)} phase1 clusters")
    
    return brute_map

def train_knn_classifier(features, labels, n_neighbors=15, use_gpu=False):
    """Train KNN classifier"""
    
    print(f"Training KNN classifier (k={n_neighbors})...")
    start_time = time.time()
    
    if use_gpu and GPU_AVAILABLE:
        # GPU KNN
        knn = cuKNeighborsClassifier(n_neighbors=n_neighbors)
        knn.fit(features, labels)
        method = "GPU"
    else:
        # CPU KNN
        knn = KNeighborsClassifier(n_neighbors=n_neighbors, n_jobs=-1)
        knn.fit(features, labels)
        method = "CPU"
    
    training_time = time.time() - start_time
    print(f"KNN training completed in {training_time:.1f}s ({method})")
    
    return knn

def train_mlp_classifier(features, labels, use_gpu=False, epochs=200, batch_size=1024, learning_rate=0.01):
    """Train MLP classifier"""
    
    if not TORCH_AVAILABLE:
        print("Error: PyTorch not available for MLP method")
        sys.exit(1)
    
    print("Training MLP classifier...")
    start_time = time.time()
    
    # Convert to tensors
    X = torch.FloatTensor(features)
    y = torch.LongTensor(labels)
    
    # Split into train/val/test
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp)  # 0.176 * 0.85 ≈ 0.15
    
    print(f"Split: Train={len(X_train):,}, Val={len(X_val):,}, Test={len(X_test):,}")
    
    # Setup device
    device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    input_dim = features.shape[1]
    num_classes = len(np.unique(labels))
    model = MLPClassifier(input_dim, num_classes).to(device)
    
    # Create data loaders
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Learning rate scheduler - reduce LR when validation loss plateaus
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=15, min_lr=1e-6
    )
    
    # Training loop
    best_val_acc = 0.0
    patience = 25  # Increased patience for deeper network
    patience_counter = 0
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += batch_y.size(0)
            train_correct += predicted.eq(batch_y).sum().item()
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += batch_y.size(0)
                val_correct += predicted.eq(batch_y).sum().item()
        
        train_acc = 100. * train_correct / train_total
        val_acc = 100. * val_correct / val_total
        
        # Step the learning rate scheduler
        scheduler.step(val_acc)
        
        # Print progress every 10 epochs
        if (epoch + 1) % 10 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1}/{epochs}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%, LR: {current_lr:.6f}")
        
        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), 'best_mlp_model.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Load best model and test
    model.load_state_dict(torch.load('best_mlp_model.pth'))
    model.eval()
    
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)
            _, predicted = outputs.max(1)
            test_total += batch_y.size(0)
            test_correct += predicted.eq(batch_y).sum().item()
    
    test_acc = 100. * test_correct / test_total
    training_time = time.time() - start_time
    
    print(f"MLP training completed in {training_time/60:.1f} minutes")
    print(f"Final accuracies - Train: {train_acc:.2f}%, Val: {best_val_acc:.2f}%, Test: {test_acc:.2f}%")
    
    # Clean up temporary file
    if os.path.exists('best_mlp_model.pth'):
        os.remove('best_mlp_model.pth')
    
    return model, device, {
        'train_accuracy': train_acc,
        'val_accuracy': best_val_acc,
        'test_accuracy': test_acc,
        'training_time': training_time
    }

def scan_csv_files(features_dir, diagnostics_filter=None, slides_filter=None):
    """Scan CSV files for processing"""
    
    features_path = Path(features_dir)
    if not features_path.exists():
        print(f"Error: Directory not found: {features_dir}")
        sys.exit(1)
    
    csv_files = []
    
    for diagnostic_dir in features_path.iterdir():
        if diagnostic_dir.is_dir():
            diagnostic_name = diagnostic_dir.name
            
            if diagnostics_filter and diagnostic_name not in diagnostics_filter:
                continue
            
            for csv_file in diagnostic_dir.glob("*.csv"):
                slide_name = csv_file.stem
                
                if slides_filter and slide_name not in slides_filter:
                    continue
                
                csv_files.append({
                    'path': csv_file,
                    'slide_name': slide_name,
                    'diagnostic': diagnostic_name,
                    'diagnostic_category': extract_diagnostic_category(diagnostic_name),
                    'diagnostic_subtype': extract_diagnostic_subtype(diagnostic_name)
                })
    
    if not csv_files:
        print(f"Error: No CSV files found")
        sys.exit(1)
    
    return csv_files

def load_slide_csv_with_clusters(csv_info, phase1_dir):
    """Load original slide CSV and add per-slide cluster assignments"""
    
    try:
        # Load original CSV
        df = pd.read_csv(csv_info['path'])
        
        feature_cols = [col for col in df.columns if col.startswith('dim_')]
        if not feature_cols:
            return None, None
        
        features = df[feature_cols].values.astype('float32')
        
        # Create metadata
        if 'filename' not in df.columns:
            filenames = [f"{csv_info['slide_name']}_tile_{i:06d}" for i in range(len(df))]
        else:
            filenames = df['filename'].values
        
        metadata = pd.DataFrame({
            'tile_filename': filenames,
            'slide_name': csv_info['slide_name'],
            'diagnostic': csv_info['diagnostic'],
            'diagnostic_category': csv_info['diagnostic_category'],
            'diagnostic_subtype': csv_info['diagnostic_subtype'],
            'tile_index_in_slide': range(len(features)),
        })
        
        # Try to load per-slide clustering results
        phase1_path = Path(phase1_dir)
        slide_dir = phase1_path / csv_info['slide_name']
        
        # Initialize with unknown clusters
        metadata['phase1_cluster_id'] = -1
        
        # Try to get cluster assignments from sampled tiles index
        sampled_index_file = slide_dir / 'sampled_tiles_index.csv'
        if sampled_index_file.exists():
            try:
                sampled_df = pd.read_csv(sampled_index_file)
                if 'cluster' in sampled_df.columns and 'tile_filename' in sampled_df.columns:
                    # Create mapping from tile filename to cluster
                    tile_to_cluster = dict(zip(sampled_df['tile_filename'], sampled_df['cluster']))
                    
                    # Apply mapping
                    metadata['phase1_cluster_id'] = metadata['tile_filename'].map(tile_to_cluster)
                    metadata['phase1_cluster_id'] = metadata['phase1_cluster_id'].fillna(-1).astype(int)
                    
                    # Count how many tiles have cluster assignments
                    assigned_tiles = (metadata['phase1_cluster_id'] != -1).sum()
                    print(f"  Found cluster assignments for {assigned_tiles:,}/{len(metadata):,} tiles")
                    
            except Exception as e:
                print(f"  Warning: Could not load cluster assignments: {e}")
        
        return features, metadata
        
    except Exception as e:
        print(f"Error loading {csv_info['path']}: {e}")
        return None, None

def project_tiles_brute(metadata, brute_map):
    """Project tiles using brute cluster-to-cluster mapping"""
    
    projected_labels = []
    confidences = []
    
    for _, row in metadata.iterrows():
        slide_name = row['slide_name']
        phase1_cluster_id = row['phase1_cluster_id']
        
        key = (slide_name, phase1_cluster_id)
        
        if key in brute_map and phase1_cluster_id != -1:
            # Use mapping
            projected_labels.append(brute_map[key]['global_cluster_id'])
            confidences.append(brute_map[key]['confidence'])
        else:
            # Unknown cluster - assign to most common global cluster (fallback)
            projected_labels.append(-1)  # Will be handled later
            confidences.append(0.0)
    
    return np.array(projected_labels), np.array(confidences)

def project_tiles_knn(features, knn_model, batch_size=10000):
    """Project tiles using KNN classifier"""
    
    n_tiles = len(features)
    projected_labels = []
    
    for start_idx in tqdm(range(0, n_tiles, batch_size), desc="KNN projection"):
        end_idx = min(start_idx + batch_size, n_tiles)
        batch_features = features[start_idx:end_idx]
        
        # Predict
        batch_predictions = knn_model.predict(batch_features)
        projected_labels.extend(batch_predictions)
    
    return np.array(projected_labels)

def project_tiles_mlp(features, mlp_model, device, batch_size=10000):
    """Project tiles using MLP classifier"""
    
    mlp_model.eval()
    n_tiles = len(features)
    projected_labels = []
    
    with torch.no_grad():
        for start_idx in tqdm(range(0, n_tiles, batch_size), desc="MLP projection"):
            end_idx = min(start_idx + batch_size, n_tiles)
            batch_features = features[start_idx:end_idx]
            
            # Convert to tensor and move to device
            batch_tensor = torch.FloatTensor(batch_features).to(device)
            
            # Predict
            outputs = mlp_model(batch_tensor)
            _, predicted = outputs.max(1)
            
            # Move back to CPU
            batch_predictions = predicted.cpu().numpy()
            projected_labels.extend(batch_predictions)
    
    return np.array(projected_labels)

def create_clustering_coordinates_csv(projected_results, train_features, train_labels, output_dir):
    """Create CSV with clustering space coordinates for all tiles"""
    
    print("Generating clustering space coordinates for all tiles...")
    
    if not VISUALIZATION_AVAILABLE:
        print("Warning: Visualization libraries not available, skipping coordinates generation")
        return None
    
    # Create combined dataset with all projected tiles
    unique_clusters = np.unique(projected_results['projected_global_cluster_id'].values)
    n_clusters = len(unique_clusters)
    
    print(f"Computing coordinates for {len(projected_results):,} tiles across {n_clusters} clusters")
    
    # Create coordinates CSV with tile info + cluster assignments
    coordinates_df = projected_results[['tile_filename', 'slide_name', 'diagnostic', 
                                     'projected_global_cluster_id', 'projection_method']].copy()
    
    # Add cluster information
    coordinates_df['cluster_id'] = coordinates_df['projected_global_cluster_id']
    
    # Save coordinates
    coords_path = Path(output_dir) / 'tile_clustering_coordinates.csv'
    coordinates_df.to_csv(coords_path, index=False)
    
    print(f"Clustering coordinates saved: {coords_path.name}")
    return coordinates_df

def load_global_umap_model(global_results_dir, use_3d=False):
    """Load the fitted UMAP model from global clustering results"""
    
    global_results_path = Path(global_results_dir)
    
    # Try to find the appropriate model file
    if use_3d:
        umap_model_path = global_results_path / 'umap_model_3d.pkl'
        if not umap_model_path.exists():
            print(f"Warning: 3D UMAP model not found at {umap_model_path}")
            print("Trying to find 2D model instead...")
            umap_model_path = global_results_path / 'umap_model_2d.pkl'
    else:
        # Try 2D first, then fallback to old naming
        umap_model_path = global_results_path / 'umap_model_2d.pkl'
        if not umap_model_path.exists():
            umap_model_path = global_results_path / 'umap_model.pkl'  # Old naming
    
    if not umap_model_path.exists():
        print(f"Warning: UMAP model not found at {umap_model_path}")
        return None, 0
    
    try:
        import pickle
        with open(umap_model_path, 'rb') as f:
            umap_model = pickle.load(f)
        
        # Detect dimensions from model
        n_components = umap_model.n_components
        print(f"Loaded {n_components}D UMAP model from: {umap_model_path.name}")
        return umap_model, n_components
        
    except Exception as e:
        print(f"Error loading UMAP model: {e}")
        return None, 0

def project_tiles_to_umap(all_features, projected_labels, umap_model, batch_size=10000):
    """Project all tiles to UMAP space using the fitted model"""
    
    if umap_model is None:
        print("No UMAP model available for projection")
        return None
    
    print(f"Projecting {len(all_features):,} tiles to UMAP space...")
    start_time = time.time()
    
    try:
        # Check for NaN values and clean them
        nan_mask = np.isnan(all_features).any(axis=1)
        n_nan = np.sum(nan_mask)
        
        if n_nan > 0:
            print(f"Warning: Found {n_nan:,} tiles with NaN values ({n_nan/len(all_features)*100:.2f}%)")
            print("Replacing NaN values with feature means...")
            
            # Replace NaN with column means
            col_means = np.nanmean(all_features, axis=0)
            all_features_clean = all_features.copy()
            
            for i in range(all_features.shape[1]):
                col_nan_mask = np.isnan(all_features_clean[:, i])
                all_features_clean[col_nan_mask, i] = col_means[i]
        else:
            all_features_clean = all_features
            print("No NaN values found in features")
        
        # Project all features in batches to manage memory
        all_umap_coords = []
        
        for start_idx in tqdm(range(0, len(all_features_clean), batch_size), desc="UMAP projection"):
            end_idx = min(start_idx + batch_size, len(all_features_clean))
            batch_features = all_features_clean[start_idx:end_idx]
            
            # Transform using the fitted UMAP model
            batch_umap = umap_model.transform(batch_features)
            all_umap_coords.append(batch_umap)
        
        # Combine all coordinates
        umap_coords = np.vstack(all_umap_coords)
        
        projection_time = time.time() - start_time
        print(f"UMAP projection completed in {projection_time:.1f}s")
        
        return umap_coords
        
    except Exception as e:
        print(f"UMAP projection failed: {e}")
        return None

def smart_sample_for_visualization(df, max_points=None, min_points_per_cluster=100):
    """Smart sampling for visualization - maintain cluster proportions while limiting total points"""
    
    total_points = len(df)
    
    # If max_points is None, show all points
    if max_points is None:
        print(f"No sampling: showing all {total_points:,} points")
        return df
    
    # If dataset is smaller than max_points, no sampling needed
    if total_points <= max_points:
        print(f"No sampling needed: {total_points:,} points <= {max_points:,} max")
        return df
    
    print(f"Smart sampling: {total_points:,} → {max_points:,} points")
    
    # Get cluster distribution
    cluster_counts = df['global_cluster_id'].value_counts()
    n_clusters = len(cluster_counts)
    
    # Calculate sampling ratio per cluster
    sampled_df_list = []
    
    for cluster_id, cluster_count in cluster_counts.items():
        cluster_data = df[df['global_cluster_id'] == cluster_id]
        
        # Calculate target points for this cluster (proportional)
        target_points = max(min_points_per_cluster, int(max_points * cluster_count / total_points))
        target_points = min(target_points, cluster_count)  # Don't exceed actual count
        
        if target_points < cluster_count:
            # Sample randomly
            sampled_cluster = cluster_data.sample(n=target_points, random_state=42)
        else:
            sampled_cluster = cluster_data
        
        sampled_df_list.append(sampled_cluster)
    
    # Combine and shuffle
    sampled_df = pd.concat(sampled_df_list, ignore_index=True)
    sampled_df = sampled_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"Sampling complete: {len(sampled_df):,} points across {sampled_df['global_cluster_id'].nunique()} clusters")
    return sampled_df

def create_umap_visualization_projected(projected_results, all_umap_coords, global_results_dir, output_dir, method_name, n_components=2, max_points=500000):
    """Create UMAP visualization combining original global clustering with projected tiles"""
    
    if all_umap_coords is None or not VISUALIZATION_AVAILABLE:
        print("Warning: Cannot create UMAP visualization")
        return None
    
    print(f"Creating combined UMAP {n_components}D visualization...")
    start_time = time.time()
    
    try:
        # Load original UMAP coordinates from global clustering
        global_results_path = Path(global_results_dir)
        original_coords_file = global_results_path / f'umap_coordinates.csv'
        
        if n_components >= 3:
            # Try to load 3D coordinates first
            original_coords_3d_file = global_results_path / f'umap_3d_coordinates.csv'
            if original_coords_3d_file.exists():
                original_coords_file = original_coords_3d_file
        
        if not original_coords_file.exists():
            print(f"Warning: Original UMAP coordinates not found at {original_coords_file}")
            print("Creating visualization with projected tiles only...")
            original_umap_df = None
        else:
            original_umap_df = pd.read_csv(original_coords_file)
            print(f"Loaded {len(original_umap_df):,} original UMAP coordinates from global clustering")
        
        # Prepare projected tiles data
        unique_clusters = np.unique(projected_results['projected_global_cluster_id'].values)
        n_clusters_projected = len(unique_clusters)
        
        print(f"Combining {len(all_umap_coords):,} projected tiles with original global clustering data")
        
        # Create DataFrame with projected tiles UMAP coordinates
        projected_umap_data = {
            'umap_x': all_umap_coords[:, 0],
            'umap_y': all_umap_coords[:, 1],
            'global_cluster_id': projected_results['projected_global_cluster_id'].values,
            'slide_name': projected_results['slide_name'].values,
            'tile_type': 'projected'  # Mark as projected
        }
        
        if n_components >= 3:
            projected_umap_data['umap_z'] = all_umap_coords[:, 2]
        
        projected_umap_df = pd.DataFrame(projected_umap_data)
        
        # Combine with original coordinates if available
        if original_umap_df is not None:
            # Add tile_type column to original data
            original_umap_df['tile_type'] = 'original'
            
            # Ensure compatible column names
            if 'umap_z' not in original_umap_df.columns and n_components >= 3:
                # If we want 3D but original only has 2D, skip 3D for original
                print("Warning: Original coordinates are 2D, but 3D requested. Using 2D for original tiles.")
            
            # Combine datasets
            combined_umap_df = pd.concat([original_umap_df, projected_umap_df], ignore_index=True)
            total_tiles = len(combined_umap_df)
            n_original = len(original_umap_df)
            n_projected = len(projected_umap_df)
            
            print(f"Combined dataset: {n_original:,} original + {n_projected:,} projected = {total_tiles:,} total tiles")
        else:
            combined_umap_df = projected_umap_df
            total_tiles = len(combined_umap_df)
            print(f"Using projected tiles only: {total_tiles:,} tiles")
        
        # Apply smart sampling for visualization if dataset is too large
        viz_umap_df = smart_sample_for_visualization(combined_umap_df, max_points=max_points, min_points_per_cluster=100)
        
        # Get all unique clusters from combined data
        unique_clusters_all = np.unique(combined_umap_df['global_cluster_id'].values)
        n_clusters = len(unique_clusters_all)
        
        # Save all UMAP coordinates (both full and sampled)
        suffix = '3d' if n_components >= 3 else '2d'
        
        # Save full coordinates
        umap_coords_path = Path(output_dir) / f'umap_coordinates_combined_{suffix}_{method_name}.csv'
        combined_umap_df.to_csv(umap_coords_path, index=False)
        
        # Save sampled coordinates for visualization
        if len(viz_umap_df) < total_tiles:
            viz_coords_path = Path(output_dir) / f'umap_coordinates_sampled_{suffix}_{method_name}.csv'
            viz_umap_df.to_csv(viz_coords_path, index=False)
        
        # Generate optimal color palette (same as global clustering)
        custom_palette = create_optimal_cluster_palette(n_clusters)
        
        if n_components >= 3:
            # Create 3D visualization with combined data
            create_3d_visualization_projected(combined_umap_df, unique_clusters_all, custom_palette, n_clusters, 
                                            None, method_name, output_dir, max_points)  # Pass None for projected_results since we have combined_umap_df
        
        # Always create 2D visualization (using first 2 components)
        fig, ax = plt.subplots(1, 1, figsize=(15, 10))  # Larger figure for combined data
        
        # Create scatter plot with optimized settings for large datasets
        point_size = 0.3  # Much smaller points for better visibility with millions of tiles
        point_alpha = 0.6  # Reduced opacity to avoid overplotting
        
        if custom_palette is not None and len(custom_palette) >= n_clusters:
            # Use custom palette - same style for all tiles
            for i, cluster_id in enumerate(unique_clusters_all):
                cluster_data = viz_umap_df[viz_umap_df['global_cluster_id'] == cluster_id]
                if len(cluster_data) > 0:
                    color = custom_palette[i % len(custom_palette)]
                    ax.scatter(cluster_data['umap_x'], cluster_data['umap_y'], 
                              c=color, s=point_size, alpha=point_alpha, label=f'Cluster {cluster_id}')
        else:
            # Use default matplotlib colors - same style for all tiles
            scatter = ax.scatter(viz_umap_df['umap_x'], viz_umap_df['umap_y'], 
                               c=viz_umap_df['global_cluster_id'], s=point_size, alpha=point_alpha, cmap='tab20')
            plt.colorbar(scatter, ax=ax, label='Cluster ID')
        
        # Set title for combined visualization
        if original_umap_df is not None:
            title = f'Combined UMAP: Global Clustering + Projected Tiles ({method_name.upper()})'
            subtitle = f'{n_clusters} clusters, {len(original_umap_df):,} original + {len(projected_umap_df):,} projected = {total_tiles:,} total tiles'
        else:
            title = f'Projected Tiles UMAP Visualization ({method_name.upper()})'
            subtitle = f'{n_clusters} clusters, {total_tiles:,} projected tiles'
        
        # Add sampling info to subtitle
        if len(viz_umap_df) < total_tiles:
            subtitle += f' (showing {len(viz_umap_df):,} sampled points)'
        
        title_suffix = f" ({n_components}D space)" if n_components >= 3 else ""
        ax.set_title(f'{title}{title_suffix}\n{subtitle}')
        
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        ax.set_aspect('equal')
        
        # Add legend with appropriate settings
        if custom_palette is not None and n_clusters <= 30:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=6)
        
        plt.tight_layout()
        suffix = '3d' if n_components >= 3 else '2d'
        plot_path = Path(output_dir) / f'combined_umap_{suffix}_{method_name}.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        umap_time = time.time() - start_time
        print(f"Combined UMAP visualization completed in {umap_time:.1f}s")
        print(f"Saved: {plot_path.name} and {umap_coords_path.name}")
        
        return all_umap_coords
        
    except Exception as e:
        print(f"UMAP visualization failed: {e}")
        print("Note: Make sure scanpy and umap-learn are installed")
        return None

def create_3d_visualization_projected(umap_df, unique_clusters, custom_palette, n_clusters, 
                                    projected_results, method_name, output_dir, max_points=500000):
    """Create 3D UMAP visualization for projected tiles"""
    
    try:
        total_tiles = len(umap_df)
        
        # Apply smart sampling for 3D visualization if dataset is too large
        viz_umap_df = smart_sample_for_visualization(umap_df, max_points=max_points, min_points_per_cluster=100)
        
        if PLOTLY_AVAILABLE:
            # Create interactive 3D plot with Plotly
            fig = go.Figure()
            
            # Optimized point settings for large datasets
            point_size = 1.5  # Smaller points for better performance
            point_opacity = 0.6  # Reduced opacity to avoid overplotting
            
            if custom_palette and len(custom_palette) >= n_clusters:
                # Use custom colors
                for i, cluster_id in enumerate(unique_clusters):
                    cluster_data = viz_umap_df[viz_umap_df['global_cluster_id'] == cluster_id]
                    if len(cluster_data) > 0:
                        color = custom_palette[i % len(custom_palette)]
                        
                        fig.add_trace(go.Scatter3d(
                            x=cluster_data['umap_x'],
                            y=cluster_data['umap_y'], 
                            z=cluster_data['umap_z'],
                            mode='markers',
                            marker=dict(
                                size=point_size,
                                color=color,
                                opacity=point_opacity
                            ),
                            name=f'Cluster {cluster_id}',
                            showlegend=(n_clusters <= 30)  # Only show legend for reasonable number of clusters
                        ))
            else:
                # Use default plotly colors
                fig.add_trace(go.Scatter3d(
                    x=viz_umap_df['umap_x'],
                    y=viz_umap_df['umap_y'],
                    z=viz_umap_df['umap_z'],
                    mode='markers',
                    marker=dict(
                        size=point_size,
                        color=viz_umap_df['global_cluster_id'],
                        colorscale='tab20',
                        opacity=point_opacity,
                        colorbar=dict(title="Cluster ID")
                    ),
                    showlegend=False
                ))
            
            # Update title with sampling information
            title_text = f'Projected Tiles 3D UMAP Visualization ({method_name.upper()})<br>'
            title_text += f'{n_clusters} clusters, {total_tiles:,} total tiles projected<br>'
            if len(viz_umap_df) < total_tiles:
                title_text += f'Showing {len(viz_umap_df):,} sampled points for visualization<br>'
            title_text += f'Using fitted 3D UMAP model from global clustering'
            
            fig.update_layout(
                title=title_text,
                scene=dict(
                    xaxis_title='UMAP 1',
                    yaxis_title='UMAP 2',
                    zaxis_title='UMAP 3'
                ),
                width=1000,
                height=800
            )
            
            # Save interactive HTML
            html_path = Path(output_dir) / f'projected_tiles_umap_3d_interactive_{method_name}.html'
            fig.write_html(str(html_path))
            print(f"3D interactive UMAP saved: {html_path.name}")
            
        elif MATPLOTLIB_3D_AVAILABLE:
            # Fallback to matplotlib 3D
            fig = plt.figure(figsize=(12, 10))
            ax = fig.add_subplot(111, projection='3d')
            
            # Optimized point settings for large datasets
            point_size = 0.5  # Much smaller points
            point_alpha = 0.6  # Reduced opacity
            
            if custom_palette and len(custom_palette) >= n_clusters:
                for i, cluster_id in enumerate(unique_clusters):
                    cluster_data = viz_umap_df[viz_umap_df['global_cluster_id'] == cluster_id]
                    if len(cluster_data) > 0:
                        color = custom_palette[i % len(custom_palette)]
                        ax.scatter(cluster_data['umap_x'], cluster_data['umap_y'], cluster_data['umap_z'],
                                 c=color, s=point_size, alpha=point_alpha, label=f'Cluster {cluster_id}')
            else:
                scatter = ax.scatter(viz_umap_df['umap_x'], viz_umap_df['umap_y'], viz_umap_df['umap_z'],
                                   c=viz_umap_df['global_cluster_id'], s=point_size, alpha=point_alpha, cmap='tab20')
                plt.colorbar(scatter, ax=ax, label='Cluster ID')
            
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2') 
            ax.set_zlabel('UMAP 3')
            
            # Update title with sampling information
            title_text = f'Projected Tiles 3D UMAP Visualization ({method_name.upper()})\n'
            title_text += f'{n_clusters} clusters, {total_tiles:,} total tiles projected\n'
            if len(viz_umap_df) < total_tiles:
                title_text += f'Showing {len(viz_umap_df):,} sampled points for visualization\n'
            title_text += f'Using fitted 3D UMAP model from global clustering'
            ax.set_title(title_text)
            
            if custom_palette and n_clusters <= 30:
                ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=6)
            
            plt.tight_layout()
            static_path = Path(output_dir) / f'projected_tiles_umap_3d_{method_name}.png'
            plt.savefig(static_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"3D static UMAP saved: {static_path.name}")
        
        else:
            print("Warning: No 3D visualization libraries available")
            
    except Exception as e:
        print(f"3D UMAP visualization failed: {e}")

def select_test_slides(csv_files, n_slides=5):
    """Select subset of slides for test mode"""
    
    print(f"Test mode: selecting {n_slides} slides for projection")
    
    # Try to get a diverse set
    cancer_slides = [f for f in csv_files if 'cancer' in f['diagnostic'].lower() and 'nocancer' not in f['diagnostic'].lower()]
    no_cancer_slides = [f for f in csv_files if 'nocancer' in f['diagnostic'].lower()]
    
    selected = []
    
    # Add cancer slides
    selected.extend(cancer_slides[:n_slides//2])
    
    # Add no-cancer slides
    selected.extend(no_cancer_slides[:n_slides//2])
    
    # Fill remaining with any slides
    remaining_needed = n_slides - len(selected)
    if remaining_needed > 0:
        remaining_slides = [f for f in csv_files if f not in selected]
        selected.extend(remaining_slides[:remaining_needed])
    
    selected_names = [f['slide_name'] for f in selected]
    print(f"Selected slides: {selected_names}")
    
    return selected

def calculate_assignment_confidence(projected_results, cluster_mapping, method):
    """Calculate assignment confidence metrics"""
    
    print("Calculating assignment confidence...")
    
    if cluster_mapping is None:
        print("Warning: No cluster mapping available, skipping confidence calculation")
        return None
    
    confidence_results = []
    
    # Group by slide and phase1 cluster
    groups = projected_results.groupby(['slide_name', 'phase1_cluster_id'])
    
    for (slide_name, phase1_cluster_id), group in groups:
        if phase1_cluster_id == -1:  # Skip unknown clusters
            continue
        
        # Find expected global cluster from mapping
        mapping_row = cluster_mapping[
            (cluster_mapping['slide_name'] == slide_name) & 
            (cluster_mapping['phase1_cluster_id'] == phase1_cluster_id)
        ]
        
        if len(mapping_row) == 0:
            continue
        
        expected_global_cluster = mapping_row['primary_global_cluster_id'].iloc[0]
        expected_confidence = mapping_row['assignment_confidence'].iloc[0]
        
        # Count actual assignments
        actual_assignments = group['projected_global_cluster_id'].values
        unique_assignments, counts = np.unique(actual_assignments, return_counts=True)
        
        # Calculate confidence metrics
        total_tiles = len(actual_assignments)
        correct_assignments = np.sum(actual_assignments == expected_global_cluster)
        assignment_confidence = correct_assignments / total_tiles if total_tiles > 0 else 0
        
        # Most common assignment
        most_common_cluster = unique_assignments[np.argmax(counts)]
        most_common_count = np.max(counts)
        most_common_confidence = most_common_count / total_tiles
        
        confidence_results.append({
            'slide_name': slide_name,
            'phase1_cluster_id': phase1_cluster_id,
            'expected_global_cluster_id': expected_global_cluster,
            'expected_confidence_from_sampling': expected_confidence,
            'total_tiles_projected': total_tiles,
            'correct_assignments': correct_assignments,
            'assignment_confidence': assignment_confidence,
            'most_common_projected_cluster': most_common_cluster,
            'most_common_count': most_common_count,
            'most_common_confidence': most_common_confidence,
            'matches_expected': most_common_cluster == expected_global_cluster,
            'projection_method': method
        })
    
    confidence_df = pd.DataFrame(confidence_results)
    
    if len(confidence_df) > 0:
        # Summary statistics
        avg_confidence = confidence_df['assignment_confidence'].mean()
        perfect_matches = confidence_df['matches_expected'].sum()
        total_clusters = len(confidence_df)
        
        print(f"Assignment confidence summary ({method}):")
        print(f"  • Average assignment confidence: {avg_confidence:.1%}")
        print(f"  • Perfect matches (most common = expected): {perfect_matches}/{total_clusters} ({perfect_matches/total_clusters:.1%})")
        print(f"  • Clusters analyzed: {total_clusters}")
    
    return confidence_df

def save_projection_results(projected_results, confidence_df, output_dir, args, total_time, method_metrics=None, 
                           all_features=None):
    """Save projection results with coordinates and UMAP visualization"""
    
    print("Saving projection results...")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Main results
    projected_results.to_csv(output_path / 'projected_tiles.csv', index=False)
    
    # Confidence results
    if confidence_df is not None:
        confidence_df.to_csv(output_path / 'assignment_confidence.csv', index=False)
    
    # Generate clustering coordinates CSV
    coordinates_df = create_clustering_coordinates_csv(projected_results, None, None, output_path)
    
    # Generate UMAP visualization using the fitted model from global clustering
    umap_coords = None
    if all_features is not None:
        # Load the UMAP model from global clustering results
        umap_model, n_components = load_global_umap_model(args.global_results, args.umap_3d)
        
        if umap_model is not None:
            # Project all tiles to UMAP space
            projected_labels = projected_results['projected_global_cluster_id'].values
            all_umap_coords = project_tiles_to_umap(all_features, projected_labels, umap_model, args.batch_size)
            
            # Create visualization
            umap_coords = create_umap_visualization_projected(projected_results, all_umap_coords, 
                                                            args.global_results, output_path, args.method, n_components, args.max_visualization_points)
    
    # Summary statistics
    summary_stats = {
        'total_tiles_projected': len(projected_results),
        'unique_slides': projected_results['slide_name'].nunique(),
        'unique_global_clusters': projected_results['projected_global_cluster_id'].nunique(),
        'projection_time_minutes': total_time / 60,
        'projection_method': args.method,
        'coordinates_generated': coordinates_df is not None,
        'umap_generated': umap_coords is not None
    }
    
    if confidence_df is not None:
        summary_stats.update({
            'average_assignment_confidence': float(confidence_df['assignment_confidence'].mean()),
            'perfect_matches': int(confidence_df['matches_expected'].sum()),
            'total_phase1_clusters_analyzed': len(confidence_df),
            'perfect_match_rate': float(confidence_df['matches_expected'].mean())
        })
    
    # Add method-specific metrics
    if method_metrics:
        summary_stats['method_metrics'] = method_metrics
    
    # Metadata
    metadata = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'parameters': {
            'phase1_dir': args.phase1_dir,
            'global_results_dir': args.global_results,
            'features_dir': args.features_dir,
            'projection_method': args.method,
            'gpu_mode': args.gpu_mode,
            'test_mode': args.test_mode,
            'batch_size': args.batch_size
        },
        'summary_statistics': summary_stats
    }
    
    # Add method-specific parameters
    if args.method == 'knn':
        metadata['parameters']['knn_neighbors'] = args.knn_neighbors
    elif args.method == 'mlp':
        metadata['parameters']['mlp_epochs'] = args.mlp_epochs
        metadata['parameters']['mlp_batch_size'] = args.mlp_batch_size
        metadata['parameters']['mlp_learning_rate'] = args.mlp_learning_rate
    
    with open(output_path / 'projection_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Results saved to: {output_dir}")
    print(f"Files created:")
    print(f"  • projected_tiles.csv - Complete projection results (compatible with 08_diagnosis_stats.py)")
    print(f"  • assignment_confidence.csv - Confidence analysis")
    print(f"  • projection_metadata.json - Summary and parameters")
    if coordinates_df is not None:
        print(f"  • tile_clustering_coordinates.csv - Clustering space coordinates")
    if umap_coords is not None:
        print(f"  • projected_tiles_umap_{args.method}.png - UMAP visualization")
        print(f"  • umap_coordinates_all_tiles_{args.method}.csv - UMAP coordinates (all tiles)")

def main():
    parser = argparse.ArgumentParser(description="Project Non-Sampled Tiles to Global Clusters")
    
    parser.add_argument('--phase1-dir', required=True, help='Phase 1 (per-slide) results directory')
    parser.add_argument('--global-results', required=True, help='Global clustering results directory')
    parser.add_argument('--features-dir', required=True, help='Original CSV features directory')
    parser.add_argument('--method', required=True, choices=['brute', 'knn', 'mlp'], 
                       help='Projection method: brute (cluster mapping), knn (K-NN classifier), mlp (neural network)')
    parser.add_argument('--output-dir', default='tile_projection_results', help='Output directory')
    parser.add_argument('--gpu-mode', action='store_true', help='Enable GPU acceleration')
    parser.add_argument('--test-mode', action='store_true', help='Test mode: process only few slides')
    parser.add_argument('--batch-size', type=int, default=10000, help='Batch size for projection (default: 10000)')
    
    # KNN-specific parameters
    parser.add_argument('--knn-neighbors', type=int, default=15, help='Number of neighbors for KNN (default: 15)')
    
    # MLP-specific parameters
    parser.add_argument('--mlp-epochs', type=int, default=200, help='Number of training epochs for MLP (default: 200)')
    parser.add_argument('--mlp-batch-size', type=int, default=1024, help='Batch size for MLP training (default: 1024)')
    parser.add_argument('--mlp-learning-rate', type=float, default=0.01, help='Learning rate for MLP (default: 0.01)')
    
    # Filtering parameters
    parser.add_argument('--diagnostics', nargs='+', help='Filter diagnostics')
    parser.add_argument('--slides-subset', nargs='+', help='Filter slides')
    
    # UMAP parameters
    parser.add_argument('--umap-3d', action='store_true', help='Use 3D UMAP instead of 2D (must match global clustering)')
    parser.add_argument('--max-visualization-points', type=int, default=None, 
                       help='Maximum points to display in UMAP visualization (default: None = show all points)')
    parser.add_argument('--min-points-per-cluster', type=int, default=100,
                       help='Minimum points per cluster in visualization sampling (default: 100)')
    
    args = parser.parse_args()
    
    print("Tile Projection to Global Clusters")
    print(f"Phase 1 directory: {args.phase1_dir}")
    print(f"Global results: {args.global_results}")
    print(f"Features directory: {args.features_dir}")
    print(f"Projection method: {args.method.upper()}")
    print(f"Output directory: {args.output_dir}")
    print(f"GPU mode: {args.gpu_mode}")
    print(f"Test mode: {args.test_mode}")
    print(f"Batch size: {args.batch_size}")
    if args.max_visualization_points is not None:
        print(f"Max visualization points: {args.max_visualization_points:,}")
    else:
        print("Max visualization points: None (showing all points)")
    print(f"Min points per cluster: {args.min_points_per_cluster}")
    
    # Check method-specific requirements
    if args.method == 'mlp' and not TORCH_AVAILABLE:
        print("Error: PyTorch not available. Install with: pip install torch torchvision")
        sys.exit(1)
    
    if args.gpu_mode:
        if args.method in ['knn'] and not GPU_AVAILABLE:
            print("Warning: GPU mode requested for KNN but CuPy/CuML not available. Using CPU.")
            args.gpu_mode = False
        elif args.method == 'mlp' and not torch.cuda.is_available():
            print("Warning: GPU mode requested for MLP but CUDA not available. Using CPU.")
            args.gpu_mode = False
    
    total_start_time = time.time()
    
    # Step 1: Load global clustering results
    global_df, cluster_mapping = load_global_clustering_results(args.global_results)
    
    # Step 2: Load sampled tiles features (for KNN and MLP methods)
    method_metrics = {}
    classifier = None
    brute_map = None
    device = None
    
    if args.method == 'brute':
        # Create brute mapping
        brute_map = create_brute_mapping(cluster_mapping)
        
    elif args.method in ['knn', 'mlp']:
        # Load training data
        train_features, train_labels, train_metadata = load_sampled_tiles_features(global_df, args.phase1_dir)
        
        if args.method == 'knn':
            # Train KNN classifier
            classifier = train_knn_classifier(train_features, train_labels, 
                                            n_neighbors=args.knn_neighbors, use_gpu=args.gpu_mode)
            method_metrics['knn_neighbors'] = args.knn_neighbors
            
        elif args.method == 'mlp':
            # Train MLP classifier
            classifier, device, mlp_metrics = train_mlp_classifier(
                train_features, train_labels, use_gpu=args.gpu_mode,
                epochs=args.mlp_epochs, batch_size=args.mlp_batch_size,
                learning_rate=args.mlp_learning_rate
            )
            method_metrics.update(mlp_metrics)
            method_metrics.update({
                'mlp_epochs': args.mlp_epochs,
                'mlp_batch_size': args.mlp_batch_size,
                'mlp_learning_rate': args.mlp_learning_rate
            })
    
    # Step 3: Scan CSV files
    csv_files = scan_csv_files(args.features_dir, diagnostics_filter=args.diagnostics, slides_filter=args.slides_subset)
    
    if args.test_mode:
        csv_files = select_test_slides(csv_files, n_slides=5)
    
    print(f"Processing {len(csv_files)} slides...")
    
    # Step 4: Process slides and project tiles
    all_projected_results = []
    all_features_for_umap = []  # Collect all features for UMAP projection
    
    for slide_idx, csv_info in enumerate(csv_files, 1):
        print(f"\n[{slide_idx}/{len(csv_files)}] Processing {csv_info['slide_name']}")
        
        # Load slide data
        features, metadata = load_slide_csv_with_clusters(csv_info, args.phase1_dir)
        
        if features is None:
            print(f"  Skipped: Could not load slide data")
            continue
        
        print(f"  Loaded {len(features):,} tiles")
        
        # Project tiles using selected method
        if args.method == 'brute':
            projected_labels, confidences = project_tiles_brute(metadata, brute_map)
            metadata['projection_confidence'] = confidences
            
        elif args.method == 'knn':
            projected_labels = project_tiles_knn(features, classifier, batch_size=args.batch_size)
            
        elif args.method == 'mlp':
            projected_labels = project_tiles_mlp(features, classifier, device, batch_size=args.batch_size)
        
        # Add projection results to metadata
        metadata['projected_global_cluster_id'] = projected_labels
        metadata['global_cluster_id'] = projected_labels  # Add compatibility column
        metadata['projection_method'] = args.method
        
        all_projected_results.append(metadata)
        all_features_for_umap.append(features)  # Store features for UMAP projection
        
        print(f"  Projected to {len(np.unique(projected_labels[projected_labels != -1]))} global clusters")
        
        # Memory cleanup (but keep features for UMAP)
        del metadata  # Keep features for now
        gc.collect()
        GPUMemoryManager.cleanup_gpu_memory()
    
    # Step 5: Combine results
    if all_projected_results:
        projected_results = pd.concat(all_projected_results, ignore_index=True)
        print(f"\nTotal tiles projected: {len(projected_results):,}")
        
        # Combine all features for UMAP projection
        combined_features = None
        if all_features_for_umap:
            combined_features = np.vstack(all_features_for_umap)
            print(f"Combined features for UMAP: {combined_features.shape}")
    else:
        print("Error: No tiles were successfully projected")
        sys.exit(1)
    
    # Step 6: Calculate assignment confidence
    confidence_df = calculate_assignment_confidence(projected_results, cluster_mapping, args.method)
    
    # Step 7: Save results
    total_time = time.time() - total_start_time
    
    save_projection_results(projected_results, confidence_df, args.output_dir, args, total_time, method_metrics,
                          combined_features)
    
    print(f"\nProjection completed!")
    print(f"Method: {args.method.upper()}")
    print(f"Total processing time: {total_time/60:.1f} minutes")
    
    # Print method-specific summary
    if args.method == 'brute':
        print(f"Brute mapping used for projection")
    elif args.method == 'knn':
        print(f"KNN classifier (k={args.knn_neighbors}) used for projection")
    elif args.method == 'mlp':
        if 'test_accuracy' in method_metrics:
            print(f"MLP classifier achieved {method_metrics['test_accuracy']:.2f}% test accuracy")

if __name__ == "__main__":
    main()