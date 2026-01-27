#!/usr/bin/env python3
"""
Feature extraction CLI wrapper (backward compatible)

Maintains the original command-line interface while using the new UNI2Extractor class.
This ensures existing scripts and workflows continue to work without modification.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from c3pro_mil.pipeline.features import UNI2Extractor
from c3pro_mil.utils import Config, setup_logger

import argparse
import logging


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description='Extract UNI2-h features from H&E image tiles'
    )
    
    parser.add_argument(
        '--input-dir',
        type=Path,
        help='Directory containing image tiles (default: from config.PATCHES_DIR)'
    )
    
    parser.add_argument(
        '--output',
        type=Path,
        help='Output file path (default: config.FEATURES_OUTPUT/features.npz)'
    )
    
    parser.add_argument(
        '--model-path',
        type=Path,
        help='Path to uni2_h.pth weights (default: auto-detect)'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size for processing (default: 32)'
    )
    
    parser.add_argument(
        '--num-workers',
        type=int,
        default=4,
        help='DataLoader worker threads (default: 4)'
    )
    
    parser.add_argument(
        '--format',
        choices=['npz', 'csv', 'both'],
        default='npz',
        help='Output format (default: npz)'
    )
    
    parser.add_argument(
        '--device',
        choices=['cuda', 'cpu', 'auto'],
        default='auto',
        help='Device to use (default: auto)'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logger(
        __name__,
        level=logging.INFO if args.verbose else logging.WARNING
    )
    
    # Load configuration
    config = Config.from_legacy()
    
    # Set defaults from config if not provided
    if args.input_dir is None:
        args.input_dir = config.PATCHES_DIR
        logger.info(f"Using PATCHES_DIR from config: {args.input_dir}")
    
    if args.output is None:
        args.output = config.FEATURES_OUTPUT / 'features.npz'
        logger.info(f"Using output path: {args.output}")
    
    # Determine device
    device = None if args.device == 'auto' else args.device
    
    # Print configuration
    logger.info("=" * 60)
    logger.info("UNI2 Feature Extraction")
    logger.info("=" * 60)
    logger.info(f"Input directory: {args.input_dir}")
    logger.info(f"Output file: {args.output}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Workers: {args.num_workers}")
    logger.info(f"Format: {args.format}")
    logger.info(f"Device: {args.device}")
    logger.info("=" * 60)
    
    # Initialize extractor
    try:
        extractor = UNI2Extractor(
            model_path=args.model_path,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            verbose=args.verbose
        )
    except Exception as e:
        logger.error(f"Failed to initialize extractor: {e}")
        return 1
    
    # Extract features
    try:
        features, paths = extractor.extract_from_directory(args.input_dir)
    except Exception as e:
        logger.error(f"Feature extraction failed: {e}")
        return 1
    
    # Save features
    try:
        extractor.save_features(
            features,
            paths,
            args.output,
            format=args.format
        )
    except Exception as e:
        logger.error(f"Failed to save features: {e}")
        return 1
    
    logger.info("=" * 60)
    logger.info("Feature extraction complete!")
    logger.info(f"Extracted {features.shape[0]} feature vectors")
    logger.info(f"Dimensions: {features.shape[1]}")
    logger.info(f"Output: {args.output}")
    logger.info("=" * 60)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
