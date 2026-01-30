#!/usr/bin/env python3
"""
Generate Spatial Heatmap from Tile Scores

This script takes a CSV of tile scores and a whole-slide image (WSI)
to generate and overlay a heatmap. It supports multiple visualization methods:

- 'avg': Sensitivity visualization - highlights areas with high average pro-cancer signal
- 'legacy': Original smoothed heatmap methods for backward compatibility
- 'raw-img': Raw HES image with GeoJSON segmentation overlay (no heatmap)

Usage:
    # Single slide - Average method (sensitivity, default)
    python 10_create_heatmap.py \
        --scores-csv spatial_analysis/tile_scores.csv \
        --slide-name '22HI050183-1-A02-1' \
        --wsi-path /path/to/slides/22HI050183-1-A02-1.svs \
        --output-image heatmaps/22HI050183-1-A02-1_heatmap.png \
        --method avg
        
    # Process multiple slides
    python 10_create_heatmap.py \
        --scores-csv spatial_analysis/tile_scores.csv \
        --slide-name '22HI050183-1-A02-1,22HI050184-1-A02-1' \
        --wsi-dir /path/to/slides/ \
        --output-dir heatmaps/ \
        --method avg
        
    # Raw HES image with GeoJSON segmentation (no heatmap)
    python 10_create_heatmap.py \
        --slide-name '22HI050183-1-A02-1' \
        --wsi-path /path/to/slides/22HI050183-1-A02-1.svs \
        --output-image raw_images/22HI050183-1-A02-1_raw.png \
        --raw-img \
        --geojson-dir /path/to/geojson/ \
        --contour-color 0,255,0 \
        --contour-thickness 3
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import Normalize, ListedColormap
from pathlib import Path
import argparse
import sys
import time
import json
from PIL import Image, ImageFilter
from tqdm import tqdm
from scipy.ndimage import gaussian_filter  # Indispensable pour le lissage

# OpenCV for drawing polygons on masks
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    print("Warning: opencv-python not found. GeoJSON masking will not be available.")
    print("Install with: pip install opencv-python-headless")

# OpenSlide for reading WSIs
try:
    import openslide
    WSI_AVAILABLE = True
except ImportError:
    WSI_AVAILABLE = False
    print("Error: openslide-python is required for reading whole-slide images")
    print("Install with: pip install openslide-python")
    print("Note: You may also need to install the OpenSlide C library")
    print("  Ubuntu/Debian: sudo apt-get install openslide-tools")
    print("  macOS: brew install openslide")
    print("  Windows: Download from https://openslide.org/download/")
    sys.exit(1)

# To avoid decompression bomb warnings for large images
Image.MAX_IMAGE_PIXELS = None

def create_custom_colormaps():
    """
    Crée des colormaps personnalisées pour les heatmaps SHAP.
    
    Returns:
        dict: Dictionnaire contenant les colormaps personnalisées
    """
    # Palette RdYlBu (Red-Yellow-Blue) - Version 11 couleurs avec bleus contrastés
    # Parfaite pour les données SHAP avec valeurs négatives (bleu), neutres (jaune), positives (rouge)
    rdylbu_colors = [
        '#A50026',  # Rouge foncé (valeurs très positives)
        '#D73027',  # Rouge
        '#F46D43',  # Rouge-orange
        '#FDAE61',  # Orange
        '#FEE090',  # Orange clair
        '#FFFFBF',  # Jaune (valeurs neutres/zéro)
        '#D1E5F0',  # Bleu très clair (de contrast)
        '#92C5DE',  # Bleu clair (de contrast)
        '#4393C3',  # Bleu moyen (de contrast)
        '#2166AC',  # Bleu foncé (de contrast)
        '#2166AC'   # Bleu très foncé (valeurs très négatives)
    ]
    
    # Créer la colormap normale (rouge = positif, bleu = négatif)
    rdylbu_cmap = ListedColormap(rdylbu_colors, name='RdYlBu_custom')
    
    # Créer la colormap inversée (bleu = positif, rouge = négatif)
    rdylbu_colors_reversed = rdylbu_colors[::-1]
    rdylbu_cmap_r = ListedColormap(rdylbu_colors_reversed, name='RdYlBu_custom_r')
    
    # Palette alternative : Version plus contrastée (9 couleurs)
    rdylbu_contrast_colors = [
        '#B2182B',  # Rouge foncé
        '#E08214',  # Orange
        '#FDB863',  # Orange clair
        '#FEE0B6',  # Beige
        '#F7F7F7',  # Blanc/gris très clair (neutre)
        '#D1E5F0',  # Bleu très clair
        '#92C5DE',  # Bleu clair
        '#4393C3',  # Bleu
        '#2166AC'   # Bleu foncé
    ]
    
    rdylbu_contrast_cmap = ListedColormap(rdylbu_contrast_colors, name='RdYlBu_contrast')
    rdylbu_contrast_cmap_r = ListedColormap(rdylbu_contrast_colors[::-1], name='RdYlBu_contrast_r')
    
    return {
        'RdYlBu_custom': rdylbu_cmap,
        'RdYlBu_custom_r': rdylbu_cmap_r,
        'RdYlBu_contrast': rdylbu_contrast_cmap,
        'RdYlBu_contrast_r': rdylbu_contrast_cmap_r
    }

# Créer les colormaps personnalisées au chargement du module
CUSTOM_COLORMAPS = create_custom_colormaps()

def get_colormap(colormap_name):
    """
    Récupère une colormap (standard matplotlib ou personnalisée).
    
    Args:
        colormap_name (str): Nom de la colormap
        
    Returns:
        matplotlib colormap object
    """
    # Vérifier d'abord si c'est une colormap personnalisée
    if colormap_name in CUSTOM_COLORMAPS:
        print(f"Using custom colormap: {colormap_name}")
        return CUSTOM_COLORMAPS[colormap_name]
    
    # Sinon, utiliser une colormap standard de matplotlib
    try:
        cmap = plt.get_cmap(colormap_name)
        print(f"Using standard colormap: {colormap_name}")
        return cmap
    except ValueError:
        print(f"Warning: Colormap '{colormap_name}' not found. Using default 'jet'.")
        return plt.get_cmap('jet')

def find_wsi_file(slide_name, wsi_dir):
    """Find the WSI file for a given slide name"""
    wsi_path = Path(wsi_dir)
    
    # Common WSI extensions
    extensions = ['.svs', '.tiff', '.tif', '.ndpi', '.vms', '.vmu', '.scn', '.mrxs', '.czi']
    
    for ext in extensions:
        candidate = wsi_path / f"{slide_name}{ext}"
        if candidate.exists():
            return candidate
    
    # If exact match not found, try to find files that start with the slide name
    for ext in extensions:
        candidates = list(wsi_path.glob(f"{slide_name}*{ext}"))
        if candidates:
            return candidates[0]  # Return the first match
    
    return None

def find_geojson_file(slide_name, geojson_dir):
    """
    Find the GeoJSON file for a given slide name.
    Handles complex filenames like: 03000664-00778236-22HI056822-1-A02-4.geojson
    where the slide name (22HI056822-1-A02-4) is embedded within the filename.
    """
    if not geojson_dir:
        return None
        
    geojson_path = Path(geojson_dir)
    
    if not geojson_path.exists():
        print(f"Warning: GeoJSON directory does not exist: {geojson_dir}")
        return None
    
    # Try exact match first (legacy support)
    candidate = geojson_path / f"{slide_name}.geojson"
    if candidate.exists():
        return candidate
    
    # Try with different extensions (legacy support)
    for ext in ['.json', '.geojson']:
        candidate = geojson_path / f"{slide_name}{ext}"
        if candidate.exists():
            return candidate
    
    # NEW: Search for slide name within complex filenames
    # Look for files that contain the slide name anywhere in the filename
    print(f"Searching for slide '{slide_name}' in complex filenames...")
    
    for ext in ['.json', '.geojson']:
        # Get all files with the extension
        all_files = list(geojson_path.glob(f"*{ext}"))
        
        for file_path in all_files:
            filename = file_path.stem  # Get filename without extension
            
            # Check if slide name is contained in the filename
            if slide_name in filename:
                print(f"Found matching GeoJSON: {file_path.name}")
                return file_path
    
    # If still not found, try a more flexible search
    # Split slide name and look for parts (in case of slight variations)
    slide_parts = slide_name.replace('-', ' ').split()
    if len(slide_parts) >= 2:  # Only try if we have meaningful parts
        main_part = slide_parts[0]  # Usually the main identifier like "22HI056822"
        
        for ext in ['.json', '.geojson']:
            all_files = list(geojson_path.glob(f"*{ext}"))
            
            for file_path in all_files:
                filename = file_path.stem
                
                # Check if the main part of slide name is in filename
                if main_part in filename and len(main_part) >= 6:  # Avoid too short matches
                    print(f"Found potential match by main identifier '{main_part}': {file_path.name}")
                    return file_path
    
    print(f"No GeoJSON file found for slide '{slide_name}' in directory '{geojson_dir}'")
    return None

def create_mask_from_geojson(geojson_path, grid_dims, downsampling):
    """
    Crée un masque binaire (uint8) à partir des polygones d'un fichier GeoJSON.
    Les coordonnées du GeoJSON sont automatiquement mises à l'échelle selon le downsampling.
    """
    if not CV2_AVAILABLE:
        print("Warning: OpenCV not available, cannot create GeoJSON mask")
        return None
        
    grid_height, grid_width = grid_dims
    # Créer un masque noir (rempli de 0)
    mask = np.zeros((grid_height, grid_width), dtype=np.uint8)

    try:
        with open(geojson_path, 'r') as f:
            geojson_data = json.load(f)
            
        features = geojson_data.get('features', [])
        if not features:
            print(f"Warning: No features found in GeoJSON file {geojson_path}")
            return (mask > 0).astype(np.float32)
            
    except FileNotFoundError:
        print(f"Warning: GeoJSON file not found at {geojson_path}")
        return None
    except json.JSONDecodeError:
        print(f"Warning: Invalid JSON format in {geojson_path}")
        return None

    polygons_drawn = 0
    for feature in features:
        geom = feature.get('geometry', {})
        if geom.get('type') == 'Polygon':
            coords = geom.get('coordinates', [])
            if coords:
                # Prendre le premier anneau du polygone (contour extérieur)
                exterior_ring = coords[0]
                
                # Mettre à l'échelle les coordonnées selon le downsampling
                scaled_coords = []
                for x, y in exterior_ring:
                    scaled_x = int(x / downsampling)
                    scaled_y = int(y / downsampling)
                    # S'assurer que les coordonnées restent dans les limites de la grille
                    scaled_x = max(0, min(scaled_x, grid_width - 1))
                    scaled_y = max(0, min(scaled_y, grid_height - 1))
                    scaled_coords.append([scaled_x, scaled_y])
                
                if len(scaled_coords) >= 3:  # Un polygone a besoin d'au moins 3 points
                    polygon = np.array(scaled_coords, dtype=np.int32)
                    # Dessiner le polygone en blanc (valeur 255) sur le masque
                    cv2.fillPoly(mask, [polygon], 255)
                    polygons_drawn += 1

    print(f"Created tissue mask from GeoJSON: {polygons_drawn} polygons drawn")
    
    # Convertir le masque en binaire (0 ou 1) pour la suite du traitement
    return (mask > 0).astype(np.float32)

def create_heatmap_and_mask_grids(df_slide, slide_dims, downsampling):
    """
    Crée deux grilles :
    1. Une grille pour les scores d'importance (valeur absolue max des scores SHAP).
    2. Une grille binaire servant de masque pour la zone tissulaire.
    """
    grid_width = int(np.ceil(slide_dims[0] / downsampling))
    grid_height = int(np.ceil(slide_dims[1] / downsampling))
    
    score_grid = np.zeros((grid_height, grid_width), dtype=np.float32)
    mask_grid = np.zeros((grid_height, grid_width), dtype=np.float32)

    coords_x = df_slide['centroid_x'].values
    coords_y = df_slide['centroid_y'].values
    scores = df_slide['shap_value'].values
    
    # Conversion des coordonnées WSI en coordonnées de la grille
    grid_x = np.clip((coords_x / downsampling).astype(int), 0, grid_width - 1)
    grid_y = np.clip((coords_y / downsampling).astype(int), 0, grid_height - 1)

    for i in range(len(scores)):
        gx, gy = grid_x[i], grid_y[i]
        
        # On utilise la valeur absolue du score pour l'importance
        # On garde le score le plus élevé si plusieurs tuiles tombent dans la même cellule
        score_abs = abs(scores[i])
        score_grid[gy, gx] = max(score_grid[gy, gx], score_abs)
        
        # On marque la présence de tissu dans la grille du masque
        mask_grid[gy, gx] = 1.0
            
    return score_grid, mask_grid

def create_score_and_density_grids(df_slide, slide_dims, downsampling):
    """
    Crée trois grilles :
    1. Grille des scores d'importance (valeur absolue max).
    2. Grille de densité (nombre de tuiles par cellule).
    3. Grille binaire de masque tissulaire.
    """
    grid_width = int(np.ceil(slide_dims[0] / downsampling))
    grid_height = int(np.ceil(slide_dims[1] / downsampling))
    
    score_grid = np.zeros((grid_height, grid_width), dtype=np.float32)
    density_grid = np.zeros((grid_height, grid_width), dtype=np.float32)  # Nouvelle grille
    mask_grid = np.zeros((grid_height, grid_width), dtype=np.float32)

    coords_x = df_slide['centroid_x'].values
    coords_y = df_slide['centroid_y'].values
    scores = df_slide['shap_value'].values
    
    grid_x = np.clip((coords_x / downsampling).astype(int), 0, grid_width - 1)
    grid_y = np.clip((coords_y / downsampling).astype(int), 0, grid_height - 1)

    for i in range(len(scores)):
        gx, gy = grid_x[i], grid_y[i]
        
        score_abs = abs(scores[i])
        score_grid[gy, gx] = max(score_grid[gy, gx], score_abs)
        density_grid[gy, gx] += 1  # On incrémente le compteur pour cette cellule
        mask_grid[gy, gx] = 1.0
            
    return score_grid, density_grid, mask_grid

def create_hotspot_visualization(df_slide, slide_dims, downsampling, threshold_percentile=75):
    """Create hotspot visualization showing only significant decision areas"""
    # Calculate grid dimensions
    grid_width = slide_dims[0] // downsampling
    grid_height = slide_dims[1] // downsampling
    grid_dims = (grid_height, grid_width)
    
    print(f"Creating hotspot visualization {grid_width}x{grid_height} (downsampling: {downsampling}x)")
    
    # Get coordinates and scores
    coords_x = df_slide['centroid_x'].values
    coords_y = df_slide['centroid_y'].values
    scores = df_slide['shap_value'].values
    
    # Remove tiles with missing coordinates
    valid_mask = ~(np.isnan(coords_x) | np.isnan(coords_y) | np.isnan(scores))
    coords_x = coords_x[valid_mask]
    coords_y = coords_y[valid_mask]
    scores = scores[valid_mask]
    
    if len(coords_x) == 0:
        print("Warning: No valid coordinates found for this slide")
        return np.full(grid_dims, np.nan), []
    
    print(f"Processing {len(coords_x):,} tiles with valid coordinates...")
    
    # Analyze score distribution first
    print(f"Score distribution analysis:")
    print(f"  • Total scores: {len(scores):,}")
    print(f"  • Score range: [{np.min(scores):.4f}, {np.max(scores):.4f}]")
    print(f"  • Score mean: {np.mean(scores):.4f}")
    print(f"  • Score std: {np.std(scores):.4f}")
    
    positive_scores = scores[scores > 0]
    negative_scores = scores[scores < 0]
    zero_scores = scores[scores == 0]
    
    print(f"  • Positive scores: {len(positive_scores):,} ({len(positive_scores)/len(scores)*100:.1f}%)")
    print(f"  • Negative scores: {len(negative_scores):,} ({len(negative_scores)/len(scores)*100:.1f}%)")
    print(f"  • Zero scores: {len(zero_scores):,} ({len(zero_scores)/len(scores)*100:.1f}%)")
    
    # Use overall percentiles instead of separate positive/negative
    # This ensures we get hotspots even if distribution is skewed
    overall_threshold_high = np.percentile(scores, threshold_percentile)
    overall_threshold_low = np.percentile(scores, 100 - threshold_percentile)
    
    print(f"Hotspot thresholds: high > {overall_threshold_high:.3f}, low < {overall_threshold_low:.3f}")
    
    # Count how many tiles would be hotspots
    high_hotspots = np.sum(scores > overall_threshold_high)
    low_hotspots = np.sum(scores < overall_threshold_low)
    print(f"Expected hotspots: {high_hotspots:,} high + {low_hotspots:,} low = {high_hotspots + low_hotspots:,} total")
    
    # Initialize grid with NaN (transparent)
    heatmap_grid = np.full(grid_dims, np.nan)
    hotspot_info = []
    
    # Convert coordinates to grid coordinates
    grid_x = np.clip((coords_x / downsampling).astype(int), 0, grid_width - 1)
    grid_y = np.clip((coords_y / downsampling).astype(int), 0, grid_height - 1)
    
    # Only show significant hotspots
    for i in range(len(scores)):
        score = scores[i]
        gx, gy = grid_x[i], grid_y[i]
        
        # Only add to heatmap if score is significant (using overall thresholds)
        if score > overall_threshold_high or score < overall_threshold_low:
            # If multiple significant tiles in same grid cell, take the most extreme
            current_val = heatmap_grid[gy, gx]
            if np.isnan(current_val):
                heatmap_grid[gy, gx] = score
            else:
                # Keep the most extreme value
                if abs(score) > abs(current_val):
                    heatmap_grid[gy, gx] = score
            
            # Store hotspot info
            hotspot_info.append({
                'x': coords_x[i],
                'y': coords_y[i], 
                'score': score,
                'grid_x': gx,
                'grid_y': gy
            })
    
    # Statistics
    valid_cells = np.sum(~np.isnan(heatmap_grid))
    total_cells = grid_dims[0] * grid_dims[1]
    coverage = (valid_cells / total_cells) * 100
    
    print(f"Hotspot statistics:")
    print(f"  • Grid size: {grid_width} x {grid_height} = {total_cells:,} cells")
    print(f"  • Hotspot cells: {valid_cells:,} ({coverage:.1f}%)")
    print(f"  • Total hotspots: {len(hotspot_info):,}")
    
    if valid_cells > 0:
        print(f"  • Score range: [{np.nanmin(heatmap_grid):.4f}, {np.nanmax(heatmap_grid):.4f}]")
        print(f"  • Score mean: {np.nanmean(heatmap_grid):.4f}")
    
    return heatmap_grid, hotspot_info

def plot_smoothed_heatmap_with_mask(score_grid, mask_grid, slide_thumb, slide_name, output_file, alpha=0.5, sigma=25.0, cmap_name='seismic'):
    """
    Génère et sauvegarde une heatmap lissée et masquée.
    - sigma: Contrôle le lissage.
    - cmap_name: Palette de couleurs (ex: 'seismic', 'YlOrRd', 'hot').
    """
    print(f"Génération de la heatmap lissée (sigma={sigma}) et masquée...")

    # 1. Lisser la grille des scores et la grille du masque
    # Le lissage du masque permet de légèrement "gonfler" la zone tissulaire pour que la heatmap ne soit pas coupée brutalement.
    smoothed_scores = gaussian_filter(score_grid, sigma=sigma)
    smoothed_mask = gaussian_filter(mask_grid, sigma=sigma)

    # 2. Créer un masque binaire final à partir du masque lissé
    # On garde toutes les zones où le masque lissé est supérieur à un petit seuil.
    # Cela évite les bords trop durs tout en contenant le "débordement".
    tissue_mask = smoothed_mask > 1.0

    # 3. Appliquer le masque aux scores lissés
    # Mettre à zéro toutes les valeurs en dehors du tissu. C'est l'étape clé !
    smoothed_scores[~tissue_mask] = 0

    # 4. Normaliser les scores pour la coloration
    # On ignore les zéros pour la normalisation pour que le fond ne fausse pas l'échelle
    non_zero_scores = smoothed_scores[smoothed_scores > 0]
    if non_zero_scores.size > 0:
        # Utilisation des percentiles pour une meilleure plage de couleurs
        vmin = np.percentile(non_zero_scores, 1)
        vmax = np.percentile(non_zero_scores, 99)
        norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
    else:
        # Cas où il n'y a aucun score à afficher
        norm = Normalize(vmin=0, vmax=1)

    # 5. Créer l'image RGBA de la heatmap
    cmap = get_colormap(cmap_name)
    heatmap_rgba = cmap(norm(smoothed_scores))
    
    # 6. Gérer la transparence (Alpha)
    # Les zones hors tissu (où smoothed_scores est 0) seront totalement transparentes.
    # Les zones de faible score seront semi-transparentes.
    alpha_channel = np.clip(smoothed_scores / (vmax + 1e-6), 0, 1) # Normalisation simple pour l'alpha
    heatmap_rgba[:, :, 3] = alpha_channel * alpha
    heatmap_rgba[~tissue_mask, 3] = 0 # Forcer la transparence totale hors du tissu

    # 7. Créer la visualisation
    fig, ax = plt.subplots(figsize=(20, 12), dpi=300)
    ax.imshow(slide_thumb, aspect='auto')
    
    heatmap_img = Image.fromarray((heatmap_rgba * 255).astype(np.uint8))
    heatmap_resized = heatmap_img.resize(slide_thumb.size, Image.Resampling.LANCZOS)
    
    ax.imshow(heatmap_resized, aspect='auto')
    
    ax.set_title(f"Heatmap d'Importance SHAP : {slide_name}", fontsize=16)
    ax.axis('off')
    
    # Ajout d'une colorbar qui correspond à notre normalisation
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.6, aspect=20, pad=0.02)
    cbar.set_label("Importance (Valeur Absolue de SHAP)", rotation=270, labelpad=20, fontsize=12)

    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight', pad_inches=0.1, facecolor='white')
    print(f"Heatmap masquée sauvegardée dans {output_file}")
    plt.close()

def plot_density_normalized_heatmap(score_grid, density_grid, mask_grid, slide_thumb, slide_name, output_file, alpha=0.7, sigma=25.0, cmap_name='seismic'):
    """
    Génère une heatmap où les scores sont normalisés par la densité cellulaire.
    """
    print(f"Génération de la heatmap normalisée par la densité (sigma={sigma})...")

    # 1. Lisser les trois grilles
    smoothed_scores = gaussian_filter(score_grid, sigma=sigma)
    smoothed_density = gaussian_filter(density_grid, sigma=sigma)
    smoothed_mask = gaussian_filter(mask_grid, sigma=sigma)
    
    # 2. Créer le masque tissulaire final
    tissue_mask = smoothed_mask > 0.01

    # 3. DIVISER les scores par la densité
    # On ajoute un petit epsilon (1e-6) à la densité pour éviter la division par zéro
    # On effectue la division uniquement à l'intérieur du masque tissulaire
    normalized_heatmap = np.zeros_like(smoothed_scores)
    normalized_heatmap[tissue_mask] = np.divide(
        smoothed_scores[tissue_mask], 
        smoothed_density[tissue_mask] + 1e-6
    )

    # 4. Normaliser le résultat pour la coloration
    non_zero_values = normalized_heatmap[normalized_heatmap > 0]
    if non_zero_values.size > 0:
        vmax = np.percentile(non_zero_values, 99)  # Utiliser un percentile pour la robustesse
        norm = Normalize(vmin=0, vmax=vmax, clip=True)
    else:
        norm = Normalize(vmin=0, vmax=1)

    # 5. Créer l'image RGBA et gérer l'alpha
    cmap = get_colormap(cmap_name)
    heatmap_rgba = cmap(norm(normalized_heatmap))
    
    # L'alpha peut être basé sur le masque pour montrer uniquement les zones de tissu
    alpha_channel = np.zeros_like(normalized_heatmap)
    alpha_channel[tissue_mask] = alpha  # Appliquer une alpha constant sur le tissu
    heatmap_rgba[:, :, 3] = alpha_channel

    # 6. Affichage et sauvegarde (identique à la fonction précédente)
    fig, ax = plt.subplots(figsize=(20, 12), dpi=300)
    ax.imshow(slide_thumb, aspect='auto')
    
    heatmap_img = Image.fromarray((heatmap_rgba * 255).astype(np.uint8))
    heatmap_resized = heatmap_img.resize(slide_thumb.size, Image.Resampling.LANCZOS)
    
    ax.imshow(heatmap_resized, aspect='auto')
    
    ax.set_title(f"Heatmap d'Importance Normalisée par la Densité : {slide_name}", fontsize=16)
    ax.axis('off')
    
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.6, aspect=20, pad=0.02)
    cbar.set_label("Importance / Densité", rotation=270, labelpad=20, fontsize=12)

    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight', pad_inches=0.1, facecolor='white')
    print(f"Heatmap normalisée sauvegardée dans {output_file}")
    plt.close()

def plot_heatmap(heatmap_grid, slide_thumb, slide_name, output_file, alpha=0.8, colormap='custom', high_res=True):
    """Plot and save the heatmap overlay in high resolution"""
    print("Generating high-resolution heatmap visualization...")
    
    # Calculate color normalization
    # Use percentiles to handle outliers
    valid_scores = heatmap_grid[~np.isnan(heatmap_grid)]
    if len(valid_scores) == 0:
        print("Warning: No valid scores to visualize")
        return
    
    # Adjust normalization for cancer diagnosis interpretation
    # For cancer cases: positive SHAP = evidence FOR cancer (RED)
    # negative SHAP = evidence AGAINST cancer (BLUE)
    # Use asymmetric range to better highlight cancer-positive areas
    vmin = np.percentile(valid_scores, 1)  # Use 1st percentile as minimum
    vmax = np.percentile(valid_scores, 99)  # Use 99th percentile as maximum
    
    # Ensure we have meaningful range and emphasize positive values
    if vmax <= 0:
        vmax = max(np.max(valid_scores), 0.001)
    if vmin >= 0:
        vmin = min(np.min(valid_scores), -0.001)
    
    # Create asymmetric normalization to emphasize cancer-positive regions
    # This makes red (cancer) more prominent
    norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
    
    print(f"Color scale: [{vmin:.4f}, {vmax:.4f}]")
    
    # Create custom colormap with softer colors
    if colormap == 'custom':
        # Define colors: Blue (low attention) -> Light Gray -> Soft Red (high attention)
        colors = ['#4575b4',  # Blue (low significance)
                 '#74add1',   # Light blue  
                 '#abd9e9',   # Very light blue
                 '#e0f3f8',   # Almost white blue
                 '#f7f7f7',   # Light gray (neutral)
                 '#fee090',   # Light yellow
                 '#fdae61',   # Light orange
                 '#f46d43',   # Soft red-orange
                 '#d73027']   # Soft red (high significance)
        
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list('custom_cancer', colors, N=256)
    else:
        try:
            cmap = plt.colormaps[colormap]
        except:
            cmap = plt.cm.get_cmap(colormap)
    
    if high_res:
        # Ultra high-resolution single heatmap
        # Calculate figure size based on heatmap dimensions for maximum quality
        aspect_ratio = heatmap_grid.shape[1] / heatmap_grid.shape[0]  # width/height
        
        # Use much larger figure size for maximum resolution
        fig_height = 20  # Increased from 12
        fig_width = fig_height * aspect_ratio
        
        # Limit maximum width to prevent memory issues
        if fig_width > 30:
            fig_width = 30
            fig_height = fig_width / aspect_ratio
        
        fig, ax = plt.subplots(1, 1, figsize=(fig_width, fig_height))
        
        # Create high-resolution background
        # The background image might have different resolution than heatmap grid
        background_extent = [0, heatmap_grid.shape[1], heatmap_grid.shape[0], 0]
        ax.imshow(slide_thumb, extent=background_extent, aspect='auto')
        
        # Create heatmap overlay using the custom colormap
        heatmap_rgba = cmap(norm(heatmap_grid))
        
        # Set alpha to 0 for NaN values (transparent)
        nan_mask = np.isnan(heatmap_grid)
        heatmap_rgba[nan_mask, 3] = 0  # Set alpha channel to 0 for NaN
        heatmap_rgba[~nan_mask, 3] = alpha  # Set alpha for valid values
        
        # Display heatmap at native resolution
        ax.imshow(heatmap_rgba, extent=[0, heatmap_grid.shape[1], heatmap_grid.shape[0], 0])
        ax.set_title(f'SHAP Score Heatmap: {slide_name}', fontsize=16, pad=20)
        ax.axis('off')
        
        # Add a colorbar
        cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), 
                           ax=ax, shrink=0.8, aspect=30, pad=0.02)
        cbar.set_label('SHAP Value\n(Contribution to Cancer Prediction)', rotation=270, labelpad=25, fontsize=14)
        
        # Add color scale explanation
        fig.text(0.5, 0.02, 
                'Red: High Cancer Significance | Yellow: Moderate | Blue: Low Significance / Non-Cancer',
                ha='center', fontsize=14, style='italic')
        
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.08)
        
        # Save with maximum quality settings
        plt.savefig(output_file, 
                   dpi=600,  # Increased from 300 for ultra-high resolution
                   bbox_inches='tight', 
                   facecolor='white',
                   edgecolor='none',
                   format='png',
                   pil_kwargs={'optimize': False, 'compress_level': 1})  # Minimal compression for best quality
        
        print(f"Ultra high-resolution heatmap saved to {output_file} (DPI: 600)")
        plt.close()
        
    else:
        # Original side-by-side layout (kept for backward compatibility)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 12))
        
        # Left panel: Original slide
        ax1.imshow(slide_thumb)
        ax1.set_title(f'Original Slide: {slide_name}', fontsize=14)
        ax1.axis('off')
        
        # Right panel: Heatmap overlay
        ax2.imshow(slide_thumb)
        
        # Create heatmap overlay
        try:
            cmap = plt.colormaps[colormap]
            heatmap_rgba = cmap(norm(heatmap_grid))
        except:
            heatmap_rgba = plt.cm.get_cmap(colormap)(norm(heatmap_grid))
        
        # Set alpha to 0 for NaN values (transparent)
        nan_mask = np.isnan(heatmap_grid)
        heatmap_rgba[nan_mask, 3] = 0  # Set alpha channel to 0 for NaN
        heatmap_rgba[~nan_mask, 3] = alpha  # Set alpha for valid values
        
        # Resize heatmap to match thumbnail dimensions
        heatmap_pil = Image.fromarray((heatmap_rgba * 255).astype(np.uint8))
        heatmap_resized = heatmap_pil.resize(slide_thumb.size, Image.Resampling.NEAREST)
        
        ax2.imshow(heatmap_resized)
        ax2.set_title(f'SHAP Score Heatmap: {slide_name}', fontsize=14)
        ax2.axis('off')
        
        # Add a colorbar
        try:
            cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), 
                               ax=[ax1, ax2], shrink=0.6, aspect=40, pad=0.02)
        except:
            cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=colormap), 
                               ax=[ax1, ax2], shrink=0.6, aspect=40, pad=0.02)
        cbar.set_label('SHAP Value\n(Contribution to Cancer Prediction)', rotation=270, labelpad=25, fontsize=12)
        
        # Add color scale explanation
        fig.text(0.5, 0.02, 
                'Red: Strong evidence for Cancer | White: Neutral | Blue: Strong evidence for No Cancer',
                ha='center', fontsize=12, style='italic')
        
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.08)
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Heatmap saved to {output_file}")
        plt.close()


def create_raw_image_with_geojson(slide_thumb, slide_dims, downsampling=16, geojson_path=None, contour_color=(255, 0, 0), contour_thickness=2):
    """
    Crée une image HES brute avec la segmentation GeoJSON projetée dessus.
    
    Args:
        slide_thumb: Image thumbnail de la lame
        slide_dims: Dimensions de la lame (width, height)
        downsampling: Facteur de sous-échantillonnage
        geojson_path: Chemin vers le fichier GeoJSON
        contour_color: Couleur des contours (R, G, B)
        contour_thickness: Épaisseur des contours
    
    Returns:
        PIL Image: Image HES avec contours GeoJSON
    """
    print(f"Génération de l'image HES brute avec segmentation GeoJSON...")
    
    # Convertir l'image en RGB si nécessaire
    if slide_thumb.mode != 'RGB':
        slide_thumb = slide_thumb.convert('RGB')
    
    # Créer une copie pour dessiner les contours
    result_image = slide_thumb.copy()
    
    if not geojson_path or not CV2_AVAILABLE:
        print("Warning: GeoJSON path not provided or OpenCV not available. Returning raw image without contours.")
        return result_image
    
    try:
        # Charger le GeoJSON
        with open(geojson_path, 'r') as f:
            geojson_data = json.load(f)
            
        features = geojson_data.get('features', [])
        if not features:
            print(f"Warning: No features found in GeoJSON file {geojson_path}")
            return result_image
            
    except FileNotFoundError:
        print(f"Warning: GeoJSON file not found at {geojson_path}")
        return result_image
    except json.JSONDecodeError:
        print(f"Warning: Invalid JSON format in {geojson_path}")
        return result_image
    
    # Convertir l'image PIL en array numpy pour OpenCV
    img_array = np.array(result_image)
    
    # Calculer les dimensions de la grille
    grid_width = int(np.ceil(slide_dims[0] / downsampling))
    grid_height = int(np.ceil(slide_dims[1] / downsampling))
    
    # Redimensionner l'image pour correspondre à la grille
    img_resized = cv2.resize(img_array, (grid_width, grid_height))
    
    polygons_drawn = 0
    for feature in features:
        geom = feature.get('geometry', {})
        if geom.get('type') == 'Polygon':
            coords = geom.get('coordinates', [])
            if coords:
                # Prendre le premier anneau du polygone (contour extérieur)
                exterior_ring = coords[0]
                
                # Mettre à l'échelle les coordonnées selon le downsampling
                scaled_coords = []
                for x, y in exterior_ring:
                    scaled_x = int(x / downsampling)
                    scaled_y = int(y / downsampling)
                    # S'assurer que les coordonnées restent dans les limites de la grille
                    scaled_x = max(0, min(scaled_x, grid_width - 1))
                    scaled_y = max(0, min(scaled_y, grid_height - 1))
                    scaled_coords.append([scaled_x, scaled_y])
                
                if len(scaled_coords) >= 3:  # Un polygone a besoin d'au moins 3 points
                    polygon = np.array(scaled_coords, dtype=np.int32)
                    # Dessiner le contour du polygone
                    cv2.polylines(img_resized, [polygon], isClosed=True, color=contour_color, thickness=contour_thickness)
                    polygons_drawn += 1
    
    print(f"Drawn {polygons_drawn} polygon contours on raw image")
    
    # Redimensionner l'image de retour à la taille originale du thumbnail
    final_img_array = cv2.resize(img_resized, slide_thumb.size)
    
    # Convertir de retour en image PIL
    result_image = Image.fromarray(final_img_array)
    
    return result_image

def create_avg_heatmap(df_slide, slide_dims, slide_thumb, downsampling=16, sigma=25.0, percentile_clip=99.0, colormap='RdYlBu_custom', alpha=0.7, geojson_path=None):
    """
    Génère une heatmap basée sur la MOYENNE, masquée pour ne pas déborder du tissu.
    Utilise un masque GeoJSON précis si disponible, sinon utilise un masque basé sur les tuiles.
    """
    print(f"Génération de la heatmap par MOYENNE (sigma={sigma}, percentile={percentile_clip})...")
    grid_width = int(np.ceil(slide_dims[0] / downsampling))
    grid_height = int(np.ceil(slide_dims[1] / downsampling))

    df_pro_cancer = df_slide.copy()
    df_pro_cancer['shap_value'] = df_pro_cancer['shap_value'].clip(lower=0)

    score_sum_grid = np.zeros((grid_height, grid_width), dtype=np.float64)
    tile_count_grid = np.zeros((grid_height, grid_width), dtype=np.int32)

    coords_x = df_pro_cancer['centroid_x'].values
    coords_y = df_pro_cancer['centroid_y'].values
    scores = df_pro_cancer['shap_value'].values
    
    grid_x = np.clip((coords_x / downsampling).astype(int), 0, grid_width - 1)
    grid_y = np.clip((coords_y / downsampling).astype(int), 0, grid_height - 1)

    for i in range(len(scores)):
        score_sum_grid[grid_y[i], grid_x[i]] += scores[i]
        tile_count_grid[grid_y[i], grid_x[i]] += 1
    
    avg_grid = np.zeros_like(score_sum_grid)
    non_zero_mask = tile_count_grid > 0
    avg_grid[non_zero_mask] = score_sum_grid[non_zero_mask] / tile_count_grid[non_zero_mask]

    # Lissage de la grille des scores
    smoothed_grid = gaussian_filter(avg_grid, sigma=sigma)

    # NOUVEAU: Création du masque de tissu précis
    if geojson_path and CV2_AVAILABLE:
        print(f"Using GeoJSON mask from: {geojson_path}")
        tissue_mask = create_mask_from_geojson(geojson_path, (grid_height, grid_width), downsampling)
        if tissue_mask is not None:
            print("Successfully created precise tissue mask from GeoJSON")
        else:
            print("Failed to create GeoJSON mask, falling back to tile-based mask")
            tissue_mask = None
    else:
        tissue_mask = None

    # Fallback: masque basé sur les tuiles si pas de GeoJSON disponible
    if tissue_mask is None:
        print("Using tile-based tissue mask")
        tile_mask_grid = np.zeros((grid_height, grid_width), dtype=np.float32)
        for i in range(len(scores)):
            tile_mask_grid[grid_y[i], grid_x[i]] = 1.0
        
        # Lissage du masque basé sur les tuiles
        smoothed_mask = gaussian_filter(tile_mask_grid, sigma=sigma)
        tissue_mask = smoothed_mask > 0.01

    # ÉTAPE CLÉ: Application du masque de tissu
    # On met à zéro tous les pixels de la heatmap qui sont en dehors du masque de tissu
    smoothed_grid[tissue_mask == 0] = 0

    non_zero_scores = smoothed_grid[smoothed_grid > 0]
    if non_zero_scores.size == 0: 
        print("Aucun score positif après lissage, création d'une heatmap neutre")
        vmax = 1.0
    else:
        vmax = np.percentile(non_zero_scores, percentile_clip)
    
    norm = Normalize(vmin=0, vmax=vmax, clip=True)

    cmap = get_colormap(colormap)
    heatmap_rgba = cmap(norm(smoothed_grid))
    
    # Gestion de la transparence
    alpha_channel = (smoothed_grid > 0).astype(float) * alpha
    heatmap_rgba[:, :, 3] = alpha_channel
    heatmap_rgba[tissue_mask == 0, 3] = 0  # Force la transparence totale hors du tissu

    heatmap_img = Image.fromarray((heatmap_rgba * 255).astype(np.uint8))
    heatmap_resized = heatmap_img.resize(slide_thumb.size, Image.Resampling.LANCZOS)
    
    final_image = Image.alpha_composite(slide_thumb.convert('RGBA'), heatmap_resized)
    return final_image.convert('RGB')

def create_heatmap_for_slide(df_scores, slide_name, wsi_path, output_file, method='avg', downsampling=16, alpha=0.5, sigma=25.0, background_quality=4, normalize_by_density=False, percentile_clip=99.0, colormap='RdYlBu_custom', geojson_dir=None, raw_img=False, contour_color=(255, 0, 0), contour_thickness=2):
    """
    Orchestre la création de la heatmap pour une lame, en choisissant la méthode (avg ou legacy).
    """
    print(f"\nTraitement de la lame : {slide_name} (Méthode: {method})")
    
    # Pour le mode raw-img, on n'a pas besoin des données de scores
    if not raw_img:
        df_slide = df_scores[df_scores['slide_name'] == slide_name].copy()
        if df_slide.empty:
            print(f"Erreur : Aucune donnée pour '{slide_name}'")
            return False
        print(f"Trouvé {len(df_slide):,} tuiles pour cette lame")
    else:
        print("Mode raw-img : génération de l'image HES brute avec segmentation GeoJSON")
    
    # Recherche du fichier GeoJSON correspondant
    geojson_path = None
    if geojson_dir:
        geojson_path = find_geojson_file(slide_name, geojson_dir)
        if geojson_path:
            print(f"GeoJSON trouvé: {geojson_path}")
        else:
            print(f"Aucun fichier GeoJSON trouvé pour {slide_name} dans {geojson_dir}")
    
    try:
        slide = openslide.OpenSlide(str(wsi_path))
        slide_dims = slide.level_dimensions[0]
        
        # Création du fond d'image
        thumb_downsampling = background_quality
        thumb_size = (slide_dims[0] // thumb_downsampling, slide_dims[1] // thumb_downsampling)
        slide_thumb = slide.get_thumbnail(thumb_size)
        
        if raw_img:
            # Mode raw-img : générer l'image HES brute avec segmentation GeoJSON
            final_image = create_raw_image_with_geojson(slide_thumb, slide_dims, 
                                                      downsampling=downsampling, 
                                                      geojson_path=geojson_path,
                                                      contour_color=contour_color,
                                                      contour_thickness=contour_thickness)
            final_image.save(output_file, 'PNG')
            print(f"Image HES brute avec segmentation sauvegardée dans {output_file}")
            
        elif method == 'avg':
            # Nouvelle méthode : heatmap par moyenne (sensibilité)
            final_image = create_avg_heatmap(df_slide, slide_dims, slide_thumb, 
                                           downsampling=downsampling, 
                                           sigma=sigma, 
                                           percentile_clip=percentile_clip,
                                           colormap=colormap, 
                                           alpha=alpha,
                                           geojson_path=geojson_path)
            final_image.save(output_file, 'PNG')
            print(f"Heatmap (méthode: {method}) sauvegardée dans {output_file}")
            
        elif method == 'legacy':
            # Méthodes précédentes pour compatibilité
            if normalize_by_density:
                score_grid, density_grid, mask_grid = create_score_and_density_grids(df_slide, slide_dims, downsampling)
                plot_density_normalized_heatmap(score_grid, density_grid, mask_grid, slide_thumb, slide_name, output_file, alpha=alpha, sigma=sigma, cmap_name=colormap)
            else:
                score_grid, mask_grid = create_heatmap_and_mask_grids(df_slide, slide_dims, downsampling)
                plot_smoothed_heatmap_with_mask(score_grid, mask_grid, slide_thumb, slide_name, output_file, alpha=alpha, sigma=sigma, cmap_name=colormap)
                
        else:
            print(f"Erreur : Méthode '{method}' non reconnue. Choisissez 'avg' ou 'legacy'.")
            slide.close()
            return False
        
        slide.close()
        return True
        
    except Exception as e:
        print(f"Erreur lors du traitement de la lame {slide_name}: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    parser = argparse.ArgumentParser(description="Generate spatial heatmaps from tile scores")
    parser.add_argument('--scores-csv', 
                       help='Path to the tile_scores.csv file (required for heatmap modes, not needed for --raw-img)')
    parser.add_argument('--slide-name', required=True, 
                       help='Slide name(s) to process (comma-separated for multiple)')
    parser.add_argument('--wsi-path', 
                       help='Path to a single WSI file (use with single slide)')
    parser.add_argument('--wsi-dir', 
                       help='Directory containing WSI files (use with multiple slides)')
    parser.add_argument('--output-image', 
                       help='Path to save a single output heatmap image')
    parser.add_argument('--output-dir', 
                       help='Directory to save multiple output images')
    parser.add_argument('--downsampling', type=int, default=16, 
                       help='Factor to downsample the WSI for the grid (default: 16 for higher resolution)')
    parser.add_argument('--alpha', type=float, default=0.6, 
                       help='Transparency of heatmap overlay (0.0-1.0, default: 0.6)')
    parser.add_argument('--side-by-side', action='store_true', 
                       help='Generate side-by-side comparison instead of high-resolution single heatmap')
    parser.add_argument('--sigma', type=float, default=25.0, 
                       help='Gaussian smoothing factor (default: 25.0, higher = more smoothing)')
    parser.add_argument('--background-quality', type=int, default=4, 
                       help='Background image quality factor (default: 4, lower = higher quality)')
    parser.add_argument('--hotspot-threshold', type=float, default=75.0, 
                       help='Percentile threshold for hotspots (default: 75.0, higher = fewer hotspots)')
    parser.add_argument('--normalize-by-density', action='store_true', 
                       help='Normalise la heatmap par la densité cellulaire locale')
    parser.add_argument('--method', type=str, default='avg', choices=['avg', 'legacy'],
                       help="Méthode d'agrégation des scores : 'avg' (sensibilité), ou 'legacy' (ancienne méthode)")
    parser.add_argument('--percentile-clip', type=float, default=99.0,
                       help='Percentile pour le clipping des valeurs maximales (default: 99.0)')
    parser.add_argument('--cmap', type=str, default='RdYlBu_custom',
                       help='Colormap à utiliser pour la heatmap (default: RdYlBu_custom). '
                            'Standard: seismic, YlOrRd, hot, jet, plasma, viridis. '
                            'Custom: RdYlBu_custom, RdYlBu_custom_r, RdYlBu_contrast, RdYlBu_contrast_r')
    parser.add_argument('--geojson-dir', 
                       help='Directory containing GeoJSON files for tissue masks (optional, enables precise tissue masking)')
    parser.add_argument('--raw-img', action='store_true',
                       help='Generate raw HES image with GeoJSON segmentation overlay (no heatmap)')
    parser.add_argument('--contour-color', type=str, default='255,0,0',
                       help='Color for GeoJSON contours in raw-img mode (R,G,B format, default: 255,0,0 for red)')
    parser.add_argument('--contour-thickness', type=int, default=2,
                       help='Thickness of GeoJSON contours in raw-img mode (default: 2)')
    
    args = parser.parse_args()
    
    # Parse contour color
    try:
        contour_color = tuple(map(int, args.contour_color.split(',')))
        if len(contour_color) != 3 or not all(0 <= c <= 255 for c in contour_color):
            raise ValueError("Invalid color values")
    except (ValueError, AttributeError):
        print("Warning: Invalid contour color format. Using default red (255,0,0)")
        contour_color = (255, 0, 0)
    
    print("Spatial Heatmap Generation")
    print("=" * 50)
    
    # Parse slide names
    slide_names = [s.strip() for s in args.slide_name.split(',')]
    multiple_slides = len(slide_names) > 1
    high_res_mode = not args.side_by_side  # Default to high-res unless side-by-side is requested
    
    print(f"Processing {len(slide_names)} slide(s): {slide_names}")
    print(f"Downsampling factor: {args.downsampling}")
    print(f"Background quality factor: {args.background_quality}")
    print(f"Gaussian smoothing sigma: {args.sigma}")
    print(f"Heatmap transparency: {args.alpha}")
    print(f"Density normalization: {'Enabled' if args.normalize_by_density else 'Disabled'}")
    print(f"Method: {args.method}")
    print(f"Colormap: {args.cmap}")
    print(f"Percentile clip: {args.percentile_clip}")
    print(f"GeoJSON masking: {'Enabled' if args.geojson_dir else 'Disabled'}")
    if args.geojson_dir:
        print(f"GeoJSON directory: {args.geojson_dir}")
    print(f"Raw image mode: {'Enabled' if args.raw_img else 'Disabled'}")
    if args.raw_img:
        print(f"Contour color: {contour_color}")
        print(f"Contour thickness: {args.contour_thickness}")
    print(f"Output mode: {'Raw HES image with GeoJSON' if args.raw_img else ('Side-by-side comparison' if args.side_by_side else ('Density-normalized heatmap' if args.normalize_by_density else f'{args.method.upper()} heatmap'))}")
    
    # Validate arguments
    if not args.raw_img and not args.scores_csv:
        print("Error: --scores-csv is required for heatmap modes (not needed for --raw-img)")
        sys.exit(1)
    
    if multiple_slides:
        if not args.wsi_dir:
            print("Error: --wsi-dir required when processing multiple slides")
            sys.exit(1)
        if not args.output_dir:
            print("Error: --output-dir required when processing multiple slides")
            sys.exit(1)
    else:
        if not args.wsi_path:
            print("Error: --wsi-path required when processing a single slide")
            sys.exit(1)
        if not args.output_image:
            print("Error: --output-image required when processing a single slide")
            sys.exit(1)
    
    # Load scores (only if not in raw-img mode)
    if not args.raw_img:
        print(f"\nLoading scores from: {args.scores_csv}")
        try:
            df_scores = pd.read_csv(args.scores_csv)
            print(f"Loaded scores for {len(df_scores):,} tiles from {df_scores['slide_name'].nunique()} slides")
        except Exception as e:
            print(f"Error loading scores CSV: {e}")
            sys.exit(1)
    else:
        print("\nRaw image mode: skipping scores loading")
        df_scores = None
    
    # Check if requested slides are in the data (only if not in raw-img mode)
    if not args.raw_img:
        available_slides = set(df_scores['slide_name'].unique())
        requested_slides = set(slide_names)
        missing_slides = requested_slides - available_slides
        
        if missing_slides:
            print(f"Warning: The following slides were not found in the scores CSV:")
            for slide in missing_slides:
                print(f"  • {slide}")
            slide_names = [s for s in slide_names if s in available_slides]
            if not slide_names:
                print("Error: No valid slides to process")
                sys.exit(1)
            print(f"Proceeding with {len(slide_names)} available slides")
    
    # Process slides
    success_count = 0
    
    if multiple_slides:
        # Create output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for slide_name in tqdm(slide_names, desc="Processing slides"):
            # Find WSI file
            wsi_path = find_wsi_file(slide_name, args.wsi_dir)
            if not wsi_path:
                print(f"Warning: WSI file not found for slide {slide_name}")
                continue
            
            # Generate output filename
            output_file = output_dir / f"{slide_name}_shap_heatmap.png"
            
            # Create heatmap
            if create_heatmap_for_slide(df_scores, slide_name, wsi_path, output_file, method=args.method, downsampling=args.downsampling, alpha=args.alpha, sigma=args.sigma, background_quality=args.background_quality, normalize_by_density=args.normalize_by_density, percentile_clip=args.percentile_clip, colormap=args.cmap, geojson_dir=args.geojson_dir, raw_img=args.raw_img, contour_color=contour_color, contour_thickness=args.contour_thickness):
                success_count += 1
    
    else:
        # Single slide
        slide_name = slide_names[0]
        if create_heatmap_for_slide(df_scores, slide_name, args.wsi_path, args.output_image, method=args.method, downsampling=args.downsampling, alpha=args.alpha, sigma=args.sigma, background_quality=args.background_quality, normalize_by_density=args.normalize_by_density, percentile_clip=args.percentile_clip, colormap=args.cmap, geojson_dir=args.geojson_dir, raw_img=args.raw_img, contour_color=contour_color, contour_thickness=args.contour_thickness):
            success_count = 1
    
    # Summary
    print(f"\n" + "=" * 50)
    print(f"Processing complete!")
    print(f"Successfully processed: {success_count}/{len(slide_names)} slides")
    
    if success_count > 0:
        if multiple_slides:
            if args.raw_img:
                print(f"Raw HES images with GeoJSON saved to: {args.output_dir}")
            else:
                print(f"Heatmaps saved to: {args.output_dir}")
        else:
            if args.raw_img:
                print(f"Raw HES image with GeoJSON saved to: {args.output_image}")
            else:
                print(f"Heatmap saved to: {args.output_image}")

if __name__ == "__main__":
    main()
