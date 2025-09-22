#!/usr/bin/env python3
"""
Generate Spatial Heatmap from Tile Scores

This script takes a CSV of tile scores and a whole-slide image (WSI)
to generate and overlay a heatmap based on the Averaging Grid method.

The visualization shows only significant decision hotspots where:
- Red areas: High cancer significance (strong evidence for cancer)
- Blue areas: Evidence against cancer (protective regions)
- Transparent areas: Non-significant regions (filtered out)

Usage:
    # Single slide - High-resolution heatmap with crisp background (default)
    python 10_create_heatmap.py \
        --scores-csv spatial_analysis/tile_scores.csv \
        --slide-name '22HI050183-1-A02-1' \
        --wsi-path /path/to/slides/22HI050183-1-A02-1.svs \
        --output-image heatmaps/22HI050183-1-A02-1_heatmap.png \
        --downsampling 16 \
        --background-quality 2
        
    # Single slide - Side-by-side comparison
    python 10_create_heatmap.py \
        --scores-csv spatial_analysis/tile_scores.csv \
        --slide-name '22HI050183-1-A02-1' \
        --wsi-path /path/to/slides/22HI050183-1-A02-1.svs \
        --output-image heatmaps/22HI050183-1-A02-1_heatmap.png \
        --downsampling 32 \
        --side-by-side
        
    # Process multiple slides
    python 10_create_heatmap.py \
        --scores-csv spatial_analysis/tile_scores.csv \
        --slide-name '22HI050183-1-A02-1,22HI050184-1-A02-1' \
        --wsi-dir /path/to/slides/ \
        --output-dir heatmaps/ \
        --downsampling 32
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
import argparse
import sys
import time
from PIL import Image, ImageFilter
from tqdm import tqdm
# Removed scipy imports - back to basic approach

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

def create_heatmap_for_slide(df_scores, slide_name, wsi_path, output_file, downsampling=16, high_res=True, hotspot_threshold=75.0, background_quality=4):
    """Create heatmap for a single slide"""
    print(f"\nProcessing slide: {slide_name}")
    
    # Filter scores for this slide
    df_slide = df_scores[df_scores['slide_name'] == slide_name].copy()
    
    if df_slide.empty:
        print(f"Error: No data found for slide '{slide_name}' in the scores CSV")
        return False
    
    print(f"Found {len(df_slide):,} tiles for this slide")
    
    # Load WSI
    if not Path(wsi_path).exists():
        print(f"Error: WSI file not found: {wsi_path}")
        return False
    
    try:
        print(f"Opening WSI: {wsi_path}")
        slide = openslide.OpenSlide(str(wsi_path))
        slide_dims = slide.level_dimensions[0]  # Full resolution dimensions
        print(f"Slide dimensions: {slide_dims[0]} x {slide_dims[1]} pixels")
        
        # Create a high-resolution thumbnail for the background image
        # Use a higher resolution than the heatmap grid for crisp background
        background_downsampling = max(background_quality, downsampling // 4)  # Much higher resolution for background
        thumb_size = (slide_dims[0] // background_downsampling, slide_dims[1] // background_downsampling)
        
        print(f"Creating high-resolution background (downsampling: {background_downsampling}x)")
        slide_thumb = slide.get_thumbnail(thumb_size)
        print(f"Background image size: {slide_thumb.size}")
        
        # Create hotspot visualization (only significant areas)
        heatmap_grid, hotspot_info = create_hotspot_visualization(df_slide, slide_dims, downsampling, threshold_percentile=hotspot_threshold)
        
        # Plot and save
        plot_heatmap(heatmap_grid, slide_thumb, slide_name, output_file, high_res=high_res)
        
        slide.close()
        return True
        
    except Exception as e:
        print(f"Error processing slide {slide_name}: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Generate spatial heatmaps from tile scores")
    parser.add_argument('--scores-csv', required=True, 
                       help='Path to the tile_scores.csv file')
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
# Removed smoothing parameter - using hotspot approach instead
    parser.add_argument('--background-quality', type=int, default=4, 
                       help='Background image quality factor (default: 4, lower = higher quality)')
    parser.add_argument('--hotspot-threshold', type=float, default=75.0, 
                       help='Percentile threshold for hotspots (default: 75.0, higher = fewer hotspots)')
    
    args = parser.parse_args()
    
    print("Spatial Heatmap Generation")
    print("=" * 50)
    
    # Parse slide names
    slide_names = [s.strip() for s in args.slide_name.split(',')]
    multiple_slides = len(slide_names) > 1
    high_res_mode = not args.side_by_side  # Default to high-res unless side-by-side is requested
    
    print(f"Processing {len(slide_names)} slide(s): {slide_names}")
    print(f"Downsampling factor: {args.downsampling}")
    print(f"Background quality factor: {args.background_quality}")
    print(f"Hotspot threshold: {args.hotspot_threshold}th percentile")
    print(f"Heatmap transparency: {args.alpha}")
    print(f"Output mode: {'Side-by-side comparison' if args.side_by_side else 'High-resolution hotspot visualization'}")
    
    # Validate arguments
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
    
    # Load scores
    print(f"\nLoading scores from: {args.scores_csv}")
    try:
        df_scores = pd.read_csv(args.scores_csv)
        print(f"Loaded scores for {len(df_scores):,} tiles from {df_scores['slide_name'].nunique()} slides")
    except Exception as e:
        print(f"Error loading scores CSV: {e}")
        sys.exit(1)
    
    # Check if requested slides are in the data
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
            if create_heatmap_for_slide(df_scores, slide_name, wsi_path, output_file, args.downsampling, high_res_mode, args.hotspot_threshold, args.background_quality):
                success_count += 1
    
    else:
        # Single slide
        slide_name = slide_names[0]
        if create_heatmap_for_slide(df_scores, slide_name, args.wsi_path, args.output_image, args.downsampling, high_res_mode, args.hotspot_threshold, args.background_quality):
            success_count = 1
    
    # Summary
    print(f"\n" + "=" * 50)
    print(f"Processing complete!")
    print(f"Successfully processed: {success_count}/{len(slide_names)} slides")
    
    if success_count > 0:
        if multiple_slides:
            print(f"Heatmaps saved to: {args.output_dir}")
        else:
            print(f"Heatmap saved to: {args.output_image}")

if __name__ == "__main__":
    main()
