"""
UNI2 Feature Extraction Module

Extracts 1536-dimensional features from H&E histopathology tiles
using the UNI2-h Vision Transformer model.
"""

import os
import torch
import timm
import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Union
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
from huggingface_hub import login
import warnings
import logging
import gc


class PatchDataset(Dataset):
    """
    Dataset for loading image patches from directory
    
    Recursively loads all image files (.jpg, .png, .jpeg) from directory tree.
    """
    
    def __init__(
        self,
        image_dir: Path,
        transform: Optional[transforms.Compose] = None,
        extensions: Tuple[str, ...] = ('.png', '.jpg', '.jpeg')
    ):
        """
        Initialize patch dataset
        
        Args:
            image_dir: Root directory containing images
            transform: Torchvision transforms (default: standard normalization)
            extensions: Image file extensions to load
        """
        self.image_dir = Path(image_dir)
        self.extensions = tuple(ext.lower() for ext in extensions)
        
        # Default transform (ImageNet normalization)
        if transform is None:
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        self.transform = transform
        
        # Discover all image files
        self.image_files = self._discover_images()
    
    def _discover_images(self) -> List[Path]:
        """Recursively find all image files"""
        image_files = []
        for ext in self.extensions:
            image_files.extend(self.image_dir.rglob(f'*{ext}'))
        return sorted(image_files)
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        """
        Load and transform image
        
        Returns:
            Tuple of (transformed_image, image_path)
        """
        img_path = self.image_files[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, str(img_path)
        except Exception as e:
            # Return None for failed images (will be filtered)
            warnings.warn(f"Failed to load {img_path}: {e}")
            return None, str(img_path)


class UNI2Extractor:
    """
    UNI2-h feature extraction wrapper
    
    Extracts 1536-dimensional features using Vision Transformer (ViT-B/16).
    
    Example:
        extractor = UNI2Extractor(model_path='models/uni2_h.pth')
        features, paths = extractor.extract_from_directory('/data/tiles')
        extractor.save_features(features, paths, 'features.npz')
    """
    
    def __init__(
        self,
        model_path: Optional[Path] = None,
        device: Optional[str] = None,
        batch_size: int = 32,
        num_workers: int = 4,
        hf_token: Optional[str] = None,
        verbose: bool = True
    ):
        """
        Initialize UNI2 feature extractor
        
        Args:
            model_path: Path to uni2_h.pth weights
            device: 'cuda' or 'cpu' (auto-detect if None)
            batch_size: Batch size for processing
            num_workers: DataLoader workers
            hf_token: HuggingFace token (or use HUGGING_FACE_TOKEN env var)
            verbose: Enable progress bars and logging
        """
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.verbose = verbose
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        if verbose:
            self.logger.setLevel(logging.INFO)
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        if self.verbose:
            self.logger.info(f"Using device: {self.device}")
        
        # Login to HuggingFace
        self._login_huggingface(hf_token)
        
        # Load model
        self.model = self._load_model(model_path)
    
    def _login_huggingface(self, token: Optional[str] = None):
        """Login to HuggingFace Hub"""
        token = token or os.getenv('HUGGING_FACE_TOKEN')
        if token:
            try:
                login(token=token)
                if self.verbose:
                    self.logger.info("Logged in to HuggingFace")
            except Exception as e:
                warnings.warn(f"HuggingFace login failed: {e}")
        else:
            warnings.warn(
                "HUGGING_FACE_TOKEN not set. "
                "Some models may not be accessible."
            )
    
    def _load_model(self, model_path: Optional[Path] = None) -> torch.nn.Module:
        """
        Load UNI2-h model
        
        Args:
            model_path: Path to uni2_h.pth (auto-detect if None)
        
        Returns:
            Loaded model in eval mode
        """
        # Model configuration from UNI2-h paper
        timm_kwargs = {
            "model_name": "vit_base_patch16_224",
            "pretrained": False,
            "num_classes": 0,  # No classification head
            "global_pool": "",  # Use CLS token
        }
        
        if self.verbose:
            self.logger.info("Creating ViT-B/16 architecture...")
        
        model = timm.create_model(**timm_kwargs)
        
        # Load weights
        if model_path is None:
            # Try common locations
            possible_paths = [
                Path('models/uni2_h.pth'),
                Path('uni2_h.pth'),
                Path.home() / '.cache/huggingface/hub/uni2_h.pth'
            ]
            for path in possible_paths:
                if path.exists():
                    model_path = path
                    break
        
        if model_path is None or not Path(model_path).exists():
            raise FileNotFoundError(
                f"UNI2-h weights not found. "
                f"Download from HuggingFace: mahmoodlab/uni2-h"
            )
        
        if self.verbose:
            self.logger.info(f"Loading weights from {model_path}...")
        
        state_dict = torch.load(model_path, map_location=self.device)
        model.load_state_dict(state_dict)
        
        model = model.to(self.device)
        model.eval()
        
        if self.verbose:
            self.logger.info("Model loaded successfully")
        
        return model
    
    def extract_features(
        self,
        dataloader: DataLoader,
        progress_bar: bool = True
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Extract features from dataloader
        
        Args:
            dataloader: DataLoader with images
            progress_bar: Show tqdm progress
        
        Returns:
            Tuple of (features_array, image_paths)
        """
        features_list = []
        paths_list = []
        
        iterator = tqdm(dataloader, desc="Extracting features") if progress_bar and self.verbose else dataloader
        
        with torch.no_grad():
            for batch in iterator:
                # Handle None values (failed image loads)
                images, paths = batch
                
                # Filter out None images
                valid_mask = [img is not None for img in images]
                if not any(valid_mask):
                    continue
                
                valid_images = [img for img, valid in zip(images, valid_mask) if valid]
                valid_paths = [path for path, valid in zip(paths, valid_mask) if valid]
                
                # Stack into batch
                images_batch = torch.stack(valid_images).to(self.device)
                
                # Extract features
                features = self.model(images_batch)
                
                # Ensure 2D shape
                if features.dim() == 1:
                    features = features.unsqueeze(0)
                
                features_list.append(features.cpu().numpy())
                paths_list.extend(valid_paths)
        
        # Concatenate all features
        features_array = np.vstack(features_list)
        
        if self.verbose:
            self.logger.info(f"Extracted {features_array.shape[0]} feature vectors "
                           f"({features_array.shape[1]} dimensions)")
        
        return features_array, paths_list
    
    def extract_from_directory(
        self,
        image_dir: Path,
        transform: Optional[transforms.Compose] = None
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Extract features from all images in directory
        
        Args:
            image_dir: Directory containing images
            transform: Custom transforms (default: ImageNet normalization)
        
        Returns:
            Tuple of (features_array, image_paths)
        """
        if self.verbose:
            self.logger.info(f"Loading images from {image_dir}...")
        
        # Create dataset
        dataset = PatchDataset(image_dir, transform=transform)
        
        if len(dataset) == 0:
            raise ValueError(f"No images found in {image_dir}")
        
        if self.verbose:
            self.logger.info(f"Found {len(dataset)} images")
        
        # Create dataloader
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available()
        )
        
        # Extract features
        return self.extract_features(dataloader, progress_bar=self.verbose)
    
    def save_features(
        self,
        features: np.ndarray,
        paths: List[str],
        output_path: Path,
        format: str = 'npz'
    ):
        """
        Save features to file
        
        Args:
            features: Feature array (N x D)
            paths: Image paths (length N)
            output_path: Where to save
            format: 'npz', 'csv', or 'both'
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format in ['npz', 'both']:
            npz_path = output_path.with_suffix('.npz')
            np.savez_compressed(
                npz_path,
                features=features,
                paths=np.array(paths, dtype=object)
            )
            if self.verbose:
                self.logger.info(f"Saved NPZ: {npz_path} ({features.nbytes / 1e6:.1f} MB)")
        
        if format in ['csv', 'both']:
            csv_path = output_path.with_suffix('.csv')
            df = pd.DataFrame(features)
            df['path'] = paths
            df.to_csv(csv_path, index=False)
            if self.verbose:
                self.logger.info(f"Saved CSV: {csv_path}")
    
    def cleanup(self):
        """Free GPU memory"""
        if hasattr(self, 'model'):
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    
    def __del__(self):
        """Cleanup on deletion"""
        self.cleanup()


# Convenience function for simple use cases
def extract_features_simple(
    image_dir: Path,
    output_path: Path,
    model_path: Optional[Path] = None,
    batch_size: int = 32
) -> Tuple[np.ndarray, List[str]]:
    """
    Simple feature extraction (one-liner alternative)
    
    Args:
        image_dir: Directory with images
        output_path: Where to save features
        model_path: Path to uni2_h.pth
        batch_size: Processing batch size
    
    Returns:
        Tuple of (features, paths)
    
    Example:
        features, paths = extract_features_simple(
            '/data/tiles',
            'features.npz',
            model_path='models/uni2_h.pth'
        )
    """
    extractor = UNI2Extractor(
        model_path=model_path,
        batch_size=batch_size
    )
    
    features, paths = extractor.extract_from_directory(image_dir)
    extractor.save_features(features, paths, output_path)
    
    return features, paths
