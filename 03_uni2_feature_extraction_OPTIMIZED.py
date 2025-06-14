#!/usr/bin/env python3
"""
UNI2 Feature Extraction Script - RTX 6000 Ada Optimized

This script extracts features from images using the UNI2-h model from HuggingFace.
Optimized specifically for NVIDIA RTX 6000 Ada Generation (49GB VRAM).

Copyright (c) 2024 Maxence PELLOUX
All rights reserved.

Key Optimizations:
- Dynamic batch sizing based on available VRAM
- Advanced memory management and garbage collection
- Optimized data loading with prefetching
- GPU memory monitoring and adaptive processing
- Mixed precision training with optimal settings
"""

import os
import sys
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import argparse
import timm
from tqdm import tqdm
import logging
from pathlib import Path
import gc
from concurrent.futures import ThreadPoolExecutor
from torch.utils.data import Dataset, DataLoader
from timm.data import resolve_data_config, create_transform
from huggingface_hub import login
import warnings
import psutil
import time
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class GPUMonitor:
    """Monitor GPU memory usage and provide optimization recommendations."""
    
    @staticmethod
    def get_gpu_memory_info():
        """Get current GPU memory usage."""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3  # GB
            reserved = torch.cuda.memory_reserved() / 1024**3    # GB
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3  # GB
            return {
                'allocated': allocated,
                'reserved': reserved, 
                'total': total,
                'free': total - reserved
            }
        return None
    
    @staticmethod
    def optimize_batch_size(base_batch_size, model_memory_gb=8.0):
        """Dynamically optimize batch size based on available GPU memory."""
        memory_info = GPUMonitor.get_gpu_memory_info()
        if not memory_info:
            return base_batch_size
            
        # Conservative estimate: leave 4GB buffer for model and operations
        available_memory = memory_info['free'] - 4.0
        
        # Estimate memory per sample (conservative for UNI2-h)
        memory_per_sample = 0.15  # GB per sample for 224x224 images
        
        optimal_batch_size = int(available_memory / memory_per_sample)
        optimal_batch_size = min(optimal_batch_size, base_batch_size * 4)  # Cap at 4x base
        optimal_batch_size = max(optimal_batch_size, 16)  # Minimum batch size
        
        logger.info(f"GPU Memory - Total: {memory_info['total']:.1f}GB, "
                   f"Free: {memory_info['free']:.1f}GB")
        logger.info(f"Optimized batch size: {optimal_batch_size} (base: {base_batch_size})")
        
        return optimal_batch_size

class OptimizedImageDataset(Dataset):
    """Optimized dataset with caching and memory management."""
    
    def __init__(self, image_dir=None, image_list=None, transform=None, cache_size=1000):
        self.transform = transform
        self.cache_size = cache_size
        self.image_files = []
        self._cache = {}
        
        if image_list:
            # Use provided file list
            if isinstance(image_list, str):
                # Read from file
                with open(image_list, 'r') as f:
                    self.image_files = [line.strip() for line in f if line.strip()]
            else:
                # Use list directly
                self.image_files = image_list
                
            # Validate files exist
            valid_files = []
            for file_path in self.image_files:
                if os.path.exists(file_path) and file_path.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff')):
                    valid_files.append(file_path)
            self.image_files = valid_files
            
        elif image_dir:
            # Use directory scanning (original behavior)
            self.image_dir = image_dir
            
            if not os.path.exists(image_dir):
                raise FileNotFoundError(f"Image directory not found: {image_dir}")

            # Collect all image files
            for root, _, files in os.walk(self.image_dir):
                for file in files:
                    if file.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff')):
                        self.image_files.append(os.path.join(root, file))
        else:
            raise ValueError("Either image_dir or image_list must be provided")
        
        if not self.image_files:
            raise ValueError(f"No valid images found")

        logger.info(f"Found {len(self.image_files)} images")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        
        # Check cache first
        if img_path in self._cache:
            image = self._cache[img_path]
        else:
            try:
                image = Image.open(img_path).convert('RGB')
                
                # Cache management
                if len(self._cache) < self.cache_size:
                    self._cache[img_path] = image
                    
            except Exception as e:
                logger.error(f"Error loading image {img_path}: {str(e)}")
                raise
        
        if self.transform:
            image = self.transform(image)
            
        return image, img_path

def init_uni2_model_optimized(device, hf_token):
    """Initialize UNI2-h model with optimizations for RTX 6000."""
    try:
        login(token=hf_token)
        
        timm_kwargs = {
            'img_size': 224,
            'patch_size': 14,
            'depth': 24,
            'num_heads': 24,
            'init_values': 1e-5,
            'embed_dim': 1536,
            'mlp_ratio': 2.66667 * 2,
            'num_classes': 0,
            'no_embed_class': True,
            'mlp_layer': timm.layers.SwiGLUPacked,
            'act_layer': torch.nn.SiLU,
            'reg_tokens': 8,
            'dynamic_img_size': True
        }

        model = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **timm_kwargs)
        
        # Optimize model for inference
        model.eval()
        model = model.to(device)
        
        # Enable optimizations
        if hasattr(torch, 'compile'):
            try:
                model = torch.compile(model, mode='max-autotune')
                logger.info("Model compiled with torch.compile for maximum performance")
            except Exception as e:
                logger.warning(f"torch.compile failed, continuing without: {e}")
        
        # Enable channels_last memory format for better performance
        model = model.to(memory_format=torch.channels_last)
        
        return model
        
    except Exception as e:
        logger.error(f"Error initializing model: {str(e)}")
        raise

def extract_embeddings_optimized(dataloader, model, device, use_amp=True):
    """
    Optimized feature extraction with advanced memory management.
    """
    all_embeddings = []
    all_filenames = []
    
    # Initialize GradScaler for mixed precision
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    
    # Memory optimization settings
    torch.backends.cudnn.benchmark = True  # Optimize for consistent input sizes
    torch.backends.cuda.matmul.allow_tf32 = True  # Enable TF32 for faster computation
    
    with torch.inference_mode():
        for batch_idx, (images, filenames) in enumerate(tqdm(dataloader, desc="Extracting Features")):
            try:
                # Move to GPU with optimal memory format
                images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
                
                # Mixed precision inference
                if use_amp:
                    with torch.cuda.amp.autocast():
                        features = model(images)
                else:
                    features = model(images)
                
                # Handle single sample case
                if features.dim() == 1:
                    features = features.unsqueeze(0)
                
                # Move to CPU and store
                all_embeddings.append(features.cpu())
                all_filenames.extend(filenames)
                
                # Periodic memory cleanup
                if batch_idx % 50 == 0:
                    torch.cuda.empty_cache()
                    
            except torch.cuda.OutOfMemoryError:
                logger.error(f"GPU OOM at batch {batch_idx}. Try reducing batch size.")
                torch.cuda.empty_cache()
                raise
            except Exception as e:
                logger.error(f"Error processing batch {batch_idx}: {str(e)}")
                continue
    
    if not all_embeddings:
        raise RuntimeError("No embeddings were successfully extracted")
        
    # Final memory cleanup
    torch.cuda.empty_cache()
    gc.collect()
    
    embeddings_tensor = torch.cat(all_embeddings, dim=0)
    return embeddings_tensor, all_filenames

def create_optimized_dataloader(dataset, batch_size, num_workers):
    """Create optimized DataLoader for RTX 6000."""
    
    # Optimize number of workers based on CPU cores
    max_workers = min(num_workers, psutil.cpu_count())
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=max_workers,
        pin_memory=True,
        persistent_workers=True if max_workers > 0 else False,
        prefetch_factor=4 if max_workers > 0 else 2,
        drop_last=False
    )

def save_embeddings_optimized(embeddings_tensor, filenames, output_csv):
    """Optimized embedding saving with memory management."""
    try:
        logger.info("Converting embeddings to numpy...")
        embeddings = embeddings_tensor.numpy()
        
        # Clear tensor from memory
        del embeddings_tensor
        gc.collect()
        
        logger.info("Creating DataFrame...")
        dim_cols = [f"dim_{i}" for i in range(embeddings.shape[1])]
        df = pd.DataFrame(embeddings, columns=dim_cols)
        df.insert(0, 'filename', filenames)
        
        logger.info(f"Saving to {output_csv}...")
        df.to_csv(output_csv, index=False)
        
        logger.info(f"Embeddings saved successfully: {len(df)} samples, {len(dim_cols)} dimensions")
        
    except Exception as e:
        logger.error(f"Error saving embeddings: {str(e)}")
        raise

def main(args):
    """Main execution with RTX 6000 optimizations."""
    try:
        # Device setup
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Running on device: {device}")
        
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"GPU: {gpu_name}")
            
            # RTX 6000 specific optimizations
            if "RTX 6000" in gpu_name or "A6000" in gpu_name:
                logger.info("RTX 6000/A6000 detected - applying specific optimizations")
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
        
        # Initialize model
        logger.info("Loading UNI2-h model...")
        model = init_uni2_model_optimized(device, args.hf_token)
        
        # Get transform
        transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
        
        # Optimize batch size based on GPU memory
        optimized_batch_size = GPUMonitor.optimize_batch_size(args.batch_size)
        
        # Create optimized dataset and dataloader
        logger.info("Creating optimized dataset...")
        dataset = OptimizedImageDataset(
            image_dir=getattr(args, 'image_dir', None),
            image_list=getattr(args, 'image_list', None),
            transform=transform
        )
        dataloader = create_optimized_dataloader(dataset, optimized_batch_size, args.num_workers)
        
        logger.info(f"Processing {len(dataset)} images with batch size {optimized_batch_size}")
        
        # Extract features
        start_time = time.time()
        embeddings_tensor, filenames = extract_embeddings_optimized(dataloader, model, device)
        processing_time = time.time() - start_time
        
        # Performance metrics
        images_per_second = len(dataset) / processing_time
        logger.info(f"Processing speed: {images_per_second:.1f} images/second")
        
        # Save results
        save_embeddings_optimized(embeddings_tensor, filenames, args.output_csv)
        
        logger.info("Feature extraction completed successfully!")
        logger.info(f"Total processing time: {processing_time:.1f} seconds")
        
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}")
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract features using UNI2-h (RTX 6000 Optimized)")
    
    # Input options - either directory or file list
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--image_dir", type=str,
                           help="Directory containing the images")
    input_group.add_argument("--image_list", type=str,
                           help="Text file containing list of image paths")
    
    parser.add_argument("--output_csv", type=str, required=True,
                      help="Path to save the output CSV file")
    parser.add_argument("--batch_size", type=int, default=128,
                      help="Base batch size (will be optimized automatically)")
    parser.add_argument("--num_workers", type=int, default=8,
                      help="Number of worker processes for data loading")
    parser.add_argument("--hf_token", type=str, required=True,
                      help="HuggingFace API token")
    
    args = parser.parse_args()
    main(args) 