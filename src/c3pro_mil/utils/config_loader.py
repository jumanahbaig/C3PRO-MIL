"""
Configuration management for C3PRO-MIL pipeline

Provides backward compatibility with config.py while supporting YAML configuration.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional
import warnings

# Optional YAML support
try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
    warnings.warn("PyYAML not installed. YAML config loading disabled. Install with: pip install pyyaml")


class Config:
    """
    Centralized configuration management
    
    Supports two modes:
    1. Legacy mode: Uses original config.py values
    2. YAML mode: Loads from YAML file with overrides
    
    Example:
        # Use original config.py values
        config = Config.from_legacy()
        
        # Load from YAML
        config = Config.from_yaml('configs/my_experiment.yaml')
        
        # Mix both (YAML overrides legacy)
        config = Config.from_legacy()
        config.load_yaml('configs/overrides.yaml')
    """
    
    def __init__(self, base_dir: Optional[Path] = None):
        """
        Initialize configuration
        
        Args:
            base_dir: Base directory for pipeline (default: current working directory)
        """
        # Base directories (matching original config.py)
        self.BASE_DIR = Path(base_dir) if base_dir else Path.cwd()
        self.MODELS_DIR = self.BASE_DIR / "models"
        self.DATA_DIR = self.BASE_DIR / "data"
        self.OUTPUT_DIR = self.BASE_DIR / "output"
        
        # Model paths
        self.STARDIST_MODEL = self.MODELS_DIR / "he_heavy_augment.pb"
        
        # Data paths
        self.PATCHES_DIR = self.DATA_DIR / "patches"
        self.EMBEDDINGS_DIR = self.DATA_DIR / "embeddings"
        self.VISUALIZATIONS_DIR = self.DATA_DIR / "visualizations"
        
        # Output paths
        self.TILES_OUTPUT = self.OUTPUT_DIR / "tiles"
        self.FEATURES_OUTPUT = self.OUTPUT_DIR / "features"
        self.UMAP_OUTPUT = self.OUTPUT_DIR / "umap"
        
        # Processing parameters (matching original config.py)
        self.PATCH_SIZE = 224
        self.MAGNIFICATION = 40.0
        self.PIXEL_SIZE = 0.23  # um per pixel
        
        # Feature extraction parameters
        self.BATCH_SIZE = 32
        self.FEATURE_DIM = 1536
        
        # UMAP parameters
        self.N_NEIGHBORS = 15
        self.MIN_DIST = 0.1
        self.N_COMPONENTS = 3
        
        # Additional parameters (from pipeline scripts)
        self.UMAP_SAMPLE_SIZE = 4000000  # 4M cells for UMAP
        self.UMAP_MIN_SAMPLES = 30000
        
        # Phase 1 clustering
        self.K_NEIGHBORS_P1 = 30
        self.LEIDEN_RESOLUTION_P1 = 0.6
        self.FIXED_K = 100
        
        # Phase 2 clustering
        self.K_NEIGHBORS_P2 = 40
        self.LEIDEN_RESOLUTION_P2 = 0.3
        
        # Paths for phase outputs
        self.PHASE1_OUTPUT = self.OUTPUT_DIR / "phase1_results"
        self.PHASE2_OUTPUT = self.OUTPUT_DIR / "global_clustering_results"
        self.FEATURES_DIR = self.OUTPUT_DIR / "features"
        self.TILE_DIR = self.OUTPUT_DIR / "tiles"
        
        # QuPath settings
        self.QUPATH_PROJECT = self.BASE_DIR / "qupath_project"
        
        # Create directories flag (can be disabled for read-only)
        self._auto_create_dirs = True
    
    def setup_directories(self):
        """Create all necessary directories"""
        directories = [
            self.MODELS_DIR, self.DATA_DIR, self.OUTPUT_DIR,
            self.PATCHES_DIR, self.EMBEDDINGS_DIR, self.VISUALIZATIONS_DIR,
            self.TILES_OUTPUT, self.FEATURES_OUTPUT, self.UMAP_OUTPUT,
            self.PHASE1_OUTPUT, self.PHASE2_OUTPUT, self.FEATURES_DIR, self.TILE_DIR
        ]
        
        for dir_path in directories:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def load_yaml(self, yaml_path: str):
        """
        Load configuration from YAML file
        
        YAML keys override existing config values.
        Supports nested keys with dot notation.
        
        Example YAML:
            base_dir: "/path/to/project"
            batch_size: 64
            phase1:
              k_neighbors: 35
              resolution: 0.7
        
        Args:
            yaml_path: Path to YAML configuration file
        """
        if not YAML_AVAILABLE:
            raise ImportError("PyYAML not installed. Install with: pip install pyyaml")
        
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Config file not found: {yaml_path}")
        
        with open(yaml_path) as f:
            yaml_config = yaml.safe_load(f)
        
        if yaml_config is None:
            warnings.warn(f"Empty YAML file: {yaml_path}")
            return
        
        # Apply flat keys directly
        for key, value in yaml_config.items():
            if isinstance(value, dict):
                # Handle nested configs (e.g., phase1.k_neighbors)
                prefix = key.upper()
                for nested_key, nested_value in value.items():
                    attr_name = f"{prefix}_{nested_key.upper()}"
                    if hasattr(self, attr_name):
                        setattr(self, attr_name, nested_value)
            else:
                # Direct mapping
                attr_name = key.upper()
                if hasattr(self, attr_name):
                    # Convert string paths to Path objects if original was Path
                    original_value = getattr(self, attr_name)
                    if isinstance(original_value, Path):
                        value = Path(value)
                    setattr(self, attr_name, value)
                else:
                    # New config value
                    setattr(self, attr_name, value)
        
        # Re-derive dependent paths if base_dir changed
        if 'base_dir' in yaml_config:
            self._update_paths()
    
    def _update_paths(self):
        """Update all derived paths when base_dir changes"""
        self.MODELS_DIR = self.BASE_DIR / "models"
        self.DATA_DIR = self.BASE_DIR / "data"
        self.OUTPUT_DIR = self.BASE_DIR / "output"
        self.STARDIST_MODEL = self.MODELS_DIR / "he_heavy_augment.pb"
        self.PATCHES_DIR = self.DATA_DIR / "patches"
        self.EMBEDDINGS_DIR = self.DATA_DIR / "embeddings"
        self.VISUALIZATIONS_DIR = self.DATA_DIR / "visualizations"
        self.TILES_OUTPUT = self.OUTPUT_DIR / "tiles"
        self.FEATURES_OUTPUT = self.OUTPUT_DIR / "features"
        self.UMAP_OUTPUT = self.OUTPUT_DIR / "umap"
        self.PHASE1_OUTPUT = self.OUTPUT_DIR / "phase1_results"
        self.PHASE2_OUTPUT = self.OUTPUT_DIR / "global_clustering_results"
        self.FEATURES_DIR = self.OUTPUT_DIR / "features"
        self.TILE_DIR = self.OUTPUT_DIR / "tiles"
        self.QUPATH_PROJECT = self.BASE_DIR / "qupath_project"
    
    @classmethod
    def from_legacy(cls, base_dir: Optional[Path] = None):
        """
        Create config using original config.py values
        
        Args:
            base_dir: Base directory (default: current working directory)
        
        Returns:
            Config instance with legacy values
        """
        config = cls(base_dir=base_dir)
        if config._auto_create_dirs:
            config.setup_directories()
        return config
    
    @classmethod
    def from_yaml(cls, yaml_path: str, base_dir: Optional[Path] = None):
        """
        Create config from YAML file
        
        Args:
            yaml_path: Path to YAML configuration file
            base_dir: Base directory (overridden by YAML if specified)
        
        Returns:
            Config instance with YAML values
        """
        config = cls(base_dir=base_dir)
        config.load_yaml(yaml_path)
        if config._auto_create_dirs:
            config.setup_directories()
        return config
    
    def get_os_path(self, path: Path) -> str:
        """
        Convert Path object to OS-specific string path
        (Backward compatibility with original config.py)
        
        Args:
            path: Path object
        
        Returns:
            OS-specific string path
        """
        return str(path)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Export configuration as dictionary
        
        Returns:
            Dictionary of all config values
        """
        return {
            key: str(value) if isinstance(value, Path) else value
            for key, value in self.__dict__.items()
            if not key.startswith('_')
        }
    
    def save_yaml(self, output_path: str):
        """
        Save current configuration to YAML file
        
        Args:
            output_path: Path to save YAML file
        """
        if not YAML_AVAILABLE:
            raise ImportError("PyYAML not installed. Install with: pip install pyyaml")
        
        config_dict = self.to_dict()
        
        with open(output_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
    
    def __repr__(self):
        return f"Config(base_dir={self.BASE_DIR})"


# Backward compatibility: Create default config matching original config.py
def get_default_config() -> Config:
    """Get default configuration (legacy mode)"""
    return Config.from_legacy()
