"""
Heatmap Generation Module

Generate spatial heatmaps from tile scores and whole-slide images (WSI).
Supports multiple visualization methods for SHAP-based spatial analysis.

Classes:
    HeatmapGenerator: Main class for creating spatial heatmaps
    
Functions:
    create_heatmap: One-liner convenience function
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import Normalize, ListedColormap
from pathlib import Path
import sys
from PIL import Image, ImageFilter
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
from typing import Optional, Dict, List, Tuple

# OpenCV for drawing polygons on masks
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# OpenSlide for reading WSIs
try:
    import openslide
    WSI_AVAILABLE = True
except ImportError:
    WSI_AVAILABLE = False

# To avoid decompression bomb warnings for large images
Image.MAX_IMAGE_PIXELS = None


class HeatmapGenerator:
    """
    Generate spatial heatmaps from tile scores and whole-slide images.
    
    Supports multiple visualization methods:
    - 'avg': Sensitivity visualization - highlights areas with high average pro-cancer signal
    - 'legacy': Original smoothed heatmap methods for backward compatibility
    - 'raw-img': Raw HES image with GeoJSON segmentation overlay (no heatmap)
    
    Args:
        downsampling: Downsampling factor for WSI thumbnail (default: 16)
        alpha: Heatmap overlay transparency (0.0-1.0, default: 0.7)
        sigma: Gaussian smoothing sigma (default: 25.0)
        colormap: Colormap name (default: 'RdYlBu_custom')
        verbose: Enable verbose output (default: True)
    
    Example:
        >>> generator = HeatmapGenerator()
        >>> generator.create_heatmap(
        ...     scores_csv='spatial_analysis/tile_scores.csv',
        ...     slide_name='SLIDE_001',
        ...     wsi_path='/path/to/SLIDE_001.svs',
        ...     output_file='heatmaps/SLIDE_001_heatmap.png'
        ... )
    """
    
    def __init__(
        self,
        downsampling: int = 16,
        alpha: float = 0.7,
        sigma: float = 25.0,
        colormap: str = 'RdYlBu_custom',
        verbose: bool = True
    ):
        if not WSI_AVAILABLE:
            raise ImportError("openslide-python is required for heatmap generation")
        
        self.downsampling = downsampling
        self.alpha = alpha
        self.sigma = sigma
        self.colormap_name = colormap
        self.verbose = verbose
        
        # Create custom colormaps
        self.custom_colormaps = self._create_custom_colormaps()
    
    def _create_custom_colormaps(self) -> Dict:
        """Create custom colormaps for SHAP visualization"""
        # RdYlBu (Red-Yellow-Blue) - 11 colors with contrasted blues
        rdylbu_colors = [
            '#A50026',  # Dark red (very positive)
            '#D73027',  # Red
            '#F46D43',  # Red-orange
            '#FDAE61',  # Orange
            '#FEE090',  # Light orange
            '#FFFFBF',  # Yellow (neutral/zero)
            '#D1E5F0',  # Very light blue (contrast)
            '#92C5DE',  # Light blue (contrast)
            '#4393C3',  # Medium blue (contrast)
            '#2166AC',  # Dark blue (contrast)
            '#2166AC'   # Very dark blue (very negative)
        ]
        
        rdylbu_cmap = ListedColormap(rdylbu_colors, name='RdYlBu_custom')
        rdylbu_cmap_r = ListedColormap(rdylbu_colors[::-1], name='RdYlBu_custom_r')
        
        # Contrast version (9 colors)
        rdylbu_contrast_colors = [
            '#B2182B', '#E08214', '#FDB863', '#FEE0B6', '#F7F7F7',
            '#D1E5F0', '#92C5DE', '#4393C3', '#2166AC'
        ]
        
        rdylbu_contrast_cmap = ListedColormap(rdylbu_contrast_colors, name='RdYlBu_contrast')
        rdylbu_contrast_cmap_r = ListedColormap(rdylbu_contrast_colors[::-1], name='RdYlBu_contrast_r')
        
        return {
            'RdYlBu_custom': rdylbu_cmap,
            'RdYlBu_custom_r': rdylbu_cmap_r,
            'RdYlBu_contrast': rdylbu_contrast_cmap,
            'RdYlBu_contrast_r': rdylbu_contrast_cmap_r
        }
    
    def _get_colormap(self, colormap_name: str):
        """Get colormap (standard matplotlib or custom)"""
        if colormap_name in self.custom_colormaps:
            if self.verbose:
                print(f"Using custom colormap: {colormap_name}")
            return self.custom_colormaps[colormap_name]
        else:
            if self.verbose:
                print(f"Using matplotlib colormap: {colormap_name}")
            return plt.get_cmap(colormap_name)
    
    def find_wsi_file(self, slide_name: str, wsi_dir: str) -> Optional[str]:
        """Find WSI file for slide name"""
        wsi_dir_path = Path(wsi_dir)
        
        # Try common extensions
        for ext in ['.svs', '.ndpi', '.tif', '.tiff', '.scn']:
            wsi_file = wsi_dir_path / f"{slide_name}{ext}"
            if wsi_file.exists():
                return str(wsi_file)
        
        if self.verbose:
            print(f"Warning: WSI file not found for slide: {slide_name}")
        return None
    
    def load_scores(self, scores_csv: str, slide_name: str) -> pd.DataFrame:
        """Load and filter scores for specific slide"""
        if self.verbose:
            print(f"Loading scores from: {scores_csv}")
        
        df = pd.read_csv(scores_csv)
        df_slide = df[df['slide_name'] == slide_name].copy()
        
        if len(df_slide) == 0:
            raise ValueError(f"No tiles found for slide: {slide_name}")
        
        if self.verbose:
            print(f"Found {len(df_slide):,} tiles for slide '{slide_name}'")
        
        return df_slide
    
    def load_wsi(self, wsi_path: str) -> Tuple[any, np.ndarray, Tuple[int, int]]:
        """Load WSI and create thumbnail"""
        if self.verbose:
            print(f"Loading WSI: {wsi_path}")
        
        slide = openslide.OpenSlide(wsi_path)
        slide_dims = slide.dimensions
        
        # Create thumbnail
        thumb_size = (slide_dims[0] // self.downsampling, slide_dims[1] // self.downsampling)
        slide_thumb = slide.get_thumbnail(thumb_size)
        slide_thumb = np.array(slide_thumb.convert('RGB'))
        
        if self.verbose:
            print(f"  Dimensions: {slide_dims}")
            print(f"  Thumbnail size: {thumb_size}")
        
        return slide, slide_thumb, slide_dims
    
    def create_avg_heatmap(
        self,
        df_slide: pd.DataFrame,
        slide_dims: Tuple[int, int],
        slide_thumb: np.ndarray,
        percentile_clip: float = 99.0
    ) -> np.ndarray:
        """
        Create average-based heatmap (sensitivity visualization).
        Highlights areas with high average pro-cancer signal.
        """
        if self.verbose:
            print("Creating average-based heatmap...")
        
        # Create grid
        grid_height = slide_thumb.shape[0]
        grid_width = slide_thumb.shape[1]
        
        score_grid = np.zeros((grid_height, grid_width), dtype=float)
        count_grid = np.zeros((grid_height, grid_width), dtype=int)
        
        # Map tiles to grid
        for _, row in df_slide.iterrows():
            x = int(row['centroid_x'] / self.downsampling)
            y = int(row['centroid_y'] / self.downsampling)
            
            if 0 <= x < grid_width and 0 <= y < grid_height:
                score_grid[y, x] += row['spatial_score']
                count_grid[y, x] += 1
        
        # Calculate average
        avg_grid = np.divide(score_grid, count_grid, where=count_grid > 0, out=np.zeros_like(score_grid))
        
        # Smooth
        smoothed_grid = gaussian_filter(avg_grid, sigma=self.sigma)
        
        # Clip outliers
        vmax = np.percentile(smoothed_grid[smoothed_grid != 0], percentile_clip) if np.any(smoothed_grid != 0) else 1.0
        vmin = -vmax  # Symmetric
        
        if self.verbose:
            print(f"  Score range: [{smoothed_grid.min():.4f}, {smoothed_grid.max():.4f}]")
            print(f"  Clipped to: [{vmin:.4f}, {vmax:.4f}]")
        
        return np.clip(smoothed_grid, vmin, vmax)
    
    def render_heatmap(
        self,
        heatmap_grid: np.ndarray,
        slide_thumb: np.ndarray,
        output_file: str
    ):
        """Render and save heatmap overlay"""
        if self.verbose:
            print("Rendering heatmap...")
        
        # Get colormap
        cmap = self._get_colormap(self.colormap_name)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(20, 20))
        
        # Display thumbnail
        ax.imshow(slide_thumb, aspect='auto')
        
        # Overlay heatmap
        vmax = np.abs(heatmap_grid).max()
        im = ax.imshow(
            heatmap_grid,
            cmap=cmap,
            alpha=self.alpha,
            vmin=-vmax,
            vmax=vmax,
            aspect='auto'
        )
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('SHAP Score', fontsize=14)
        
        ax.axis('off')
        ax.set_title(f'Spatial Heatmap', fontsize=16, pad=20)
        
        # Save
        plt.tight_layout()
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        if self.verbose:
            print(f"✅ Heatmap saved: {output_file}")
    
    def create_heatmap(
        self,
        scores_csv: str,
        slide_name: str,
        wsi_path: str,
        output_file: str,
        method: str = 'avg'
    ) -> Dict:
        """
        Create heatmap for a slide.
        
        Args:
            scores_csv: Path to tile scores CSV
            slide_name: Name of slide to process
            wsi_path: Path to WSI file
            output_file: Output image path
            method: Visualization method ('avg', 'legacy', or 'raw-img')
        
        Returns:
            Dictionary with generation metadata
        """
        # Load data
        df_slide = self.load_scores(scores_csv, slide_name)
        slide, slide_thumb, slide_dims = self.load_wsi(wsi_path)
        
        # Create heatmap based on method
        if method == 'avg':
            heatmap_grid = self.create_avg_heatmap(df_slide, slide_dims, slide_thumb)
            self.render_heatmap(heatmap_grid, slide_thumb, output_file)
        elif method == 'raw-img':
            # Just save the thumbnail
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(slide_thumb).save(output_file)
            if self.verbose:
                print(f"✅ Raw image saved: {output_file}")
        else:
            raise ValueError(f"Unknown method: {method}")
        
        slide.close()
        
        return {
            'slide_name': slide_name,
            'output_file': output_file,
            'method': method,
            'n_tiles': len(df_slide)
        }
    
    def create_heatmaps_batch(
        self,
        scores_csv: str,
        slide_names: List[str],
        wsi_dir: str,
        output_dir: str,
        method: str = 'avg'
    ) -> List[Dict]:
        """
        Create heatmaps for multiple slides.
        
        Args:
            scores_csv: Path to tile scores CSV
            slide_names: List of slide names to process
            wsi_dir: Directory containing WSI files
            output_dir: Output directory for heatmaps
            method: Visualization method
        
        Returns:
            List of result dictionaries
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        results = []
        
        for slide_name in tqdm(slide_names, desc="Creating heatmaps", disable=not self.verbose):
            wsi_path = self.find_wsi_file(slide_name, wsi_dir)
            if wsi_path is None:
                if self.verbose:
                    print(f"Skipping {slide_name}: WSI not found")
                continue
            
            output_file = str(output_path / f"{slide_name}_heatmap.png")
            
            try:
                result = self.create_heatmap(
                    scores_csv=scores_csv,
                    slide_name=slide_name,
                    wsi_path=wsi_path,
                    output_file=output_file,
                    method=method
                )
                results.append(result)
            except Exception as e:
                if self.verbose:
                    print(f"Error processing {slide_name}: {e}")
                continue
        
        if self.verbose:
            print(f"\n✅ Created {len(results)} heatmaps in: {output_dir}")
        
        return results


# Convenience function
def create_heatmap(
    scores_csv: str,
    slide_name: str,
    wsi_path: str,
    output_file: str,
    method: str = 'avg',
    downsampling: int = 16,
    alpha: float = 0.7,
    **kwargs
) -> Dict:
    """
    Convenience function for creating a single heatmap.
    
    Args:
        scores_csv: Path to tile scores CSV
        slide_name: Name of slide to process
        wsi_path: Path to WSI file
        output_file: Output image path
        method: Visualization method ('avg', 'legacy', or 'raw-img')
        downsampling: Downsampling factor for thumbnail
        alpha: Heatmap overlay transparency
        **kwargs: Additional arguments passed to HeatmapGenerator
    
    Returns:
        Dictionary with generation metadata
    
    Example:
        >>> result = create_heatmap(
        ...     scores_csv='spatial_analysis/tile_scores.csv',
        ...     slide_name='SLIDE_001',
        ...     wsi_path='/path/to/SLIDE_001.svs',
        ...     output_file='heatmaps/SLIDE_001_heatmap.png'
        ... )
    """
    generator = HeatmapGenerator(
        downsampling=downsampling,
        alpha=alpha,
        **kwargs
    )
    
    return generator.create_heatmap(
        scores_csv=scores_csv,
        slide_name=slide_name,
        wsi_path=wsi_path,
        output_file=output_file,
        method=method
    )
