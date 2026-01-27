#!/usr/bin/env python3
"""
Output Validation Framework
Compare outputs between original and refactored code to ensure 100% equivalence

Usage:
    # Compare individual files
    python validate_outputs.py --csv original.csv refactored.csv
    python validate_outputs.py --npz original.npz refactored.npz
    python validate_outputs.py --image original.png refactored.png
    
    # Compare entire directories
    python validate_outputs.py --directory original_output/ refactored_output/
"""

import hashlib
import pandas as pd
import numpy as np
from pathlib import Path
import argparse
import sys
from PIL import Image
import json
from typing import Tuple, Dict, Any, List


class OutputValidator:
    """Compare outputs between original and refactored code"""
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.results = []
    
    def log(self, message: str, prefix: str = "  "):
        """Print message if verbose mode enabled"""
        if self.verbose:
            print(f"{prefix}{message}")
    
    def compare_csv(self, original: Path, refactored: Path) -> Tuple[bool, str]:
        """
        Compare CSV files (order-agnostic, handles floating point precision)
        
        Returns:
            (is_identical, message)
        """
        try:
            df1 = pd.read_csv(original)
            df2 = pd.read_csv(refactored)
            
            # Check shape
            if df1.shape != df2.shape:
                return False, f"Shape mismatch: {df1.shape} vs {df2.shape}"
            
            # Check columns
            if not set(df1.columns) == set(df2.columns):
                missing_in_refactored = set(df1.columns) - set(df2.columns)
                missing_in_original = set(df2.columns) - set(df1.columns)
                msg = []
                if missing_in_refactored:
                    msg.append(f"Missing in refactored: {missing_in_refactored}")
                if missing_in_original:
                    msg.append(f"Missing in original: {missing_in_original}")
                return False, "; ".join(msg)
            
            # Sort both dataframes by all columns for order-agnostic comparison
            # Handle potential NaN values in sorting
            try:
                df1_sorted = df1.sort_values(by=list(df1.columns)).reset_index(drop=True)
                df2_sorted = df2.sort_values(by=list(df2.columns)).reset_index(drop=True)
            except:
                # If sorting fails (e.g., mixed types), compare without sorting
                df1_sorted = df1.reset_index(drop=True)
                df2_sorted = df2.reset_index(drop=True)
            
            # Compare values with tolerance for floating point
            # Use pd.testing.assert_frame_equal which handles floats properly
            try:
                pd.testing.assert_frame_equal(
                    df1_sorted, 
                    df2_sorted,
                    check_dtype=False,  # Allow minor dtype differences
                    atol=1e-7,  # Absolute tolerance for floats
                    rtol=1e-5   # Relative tolerance for floats
                )
                return True, "Identical"
            except AssertionError as e:
                # Find specific differences
                diff_mask = df1_sorted != df2_sorted
                num_diffs = diff_mask.sum().sum()
                return False, f"{num_diffs} value differences (first error: {str(e)[:100]})"
                
        except Exception as e:
            return False, f"Error comparing CSVs: {str(e)}"
    
    def compare_npz(self, original: Path, refactored: Path) -> Tuple[bool, str]:
        """
        Compare NPZ files (arrays and metadata)
        
        Returns:
            (is_identical, message)
        """
        try:
            data1 = np.load(original, allow_pickle=True)
            data2 = np.load(refactored, allow_pickle=True)
            
            # Check keys
            keys1 = set(data1.keys())
            keys2 = set(data2.keys())
            
            if keys1 != keys2:
                missing_in_refactored = keys1 - keys2
                missing_in_original = keys2 - keys1
                msg = []
                if missing_in_refactored:
                    msg.append(f"Missing in refactored: {missing_in_refactored}")
                if missing_in_original:
                    msg.append(f"Missing in original: {missing_in_original}")
                return False, "; ".join(msg)
            
            # Compare each array
            differences = []
            for key in keys1:
                arr1 = data1[key]
                arr2 = data2[key]
                
                # Check shape
                if arr1.shape != arr2.shape:
                    differences.append(f"{key}: shape mismatch {arr1.shape} vs {arr2.shape}")
                    continue
                
                # Check dtype
                if arr1.dtype != arr2.dtype:
                    self.log(f"Warning: {key} dtype differs ({arr1.dtype} vs {arr2.dtype})", prefix="    ⚠️  ")
                
                # Compare values
                try:
                    # Handle different dtypes
                    if np.issubdtype(arr1.dtype, np.floating) or np.issubdtype(arr2.dtype, np.floating):
                        # Floating point comparison with tolerance
                        if not np.allclose(arr1, arr2, rtol=1e-5, atol=1e-7, equal_nan=True):
                            max_diff = np.nanmax(np.abs(arr1 - arr2))
                            differences.append(f"{key}: values differ (max diff: {max_diff:.2e})")
                    else:
                        # Exact comparison for integers, strings, etc.
                        if not np.array_equal(arr1, arr2):
                            differences.append(f"{key}: values differ")
                except Exception as e:
                    differences.append(f"{key}: comparison error ({str(e)})")
            
            if differences:
                return False, "; ".join(differences)
            
            return True, "Identical"
            
        except Exception as e:
            return False, f"Error comparing NPZ files: {str(e)}"
    
    def compare_images(self, original: Path, refactored: Path) -> Tuple[bool, str]:
        """
        Compare image files (pixel-level comparison)
        
        Returns:
            (is_identical, message)
        """
        try:
            img1 = np.array(Image.open(original))
            img2 = np.array(Image.open(refactored))
            
            # Check shape
            if img1.shape != img2.shape:
                return False, f"Shape mismatch: {img1.shape} vs {img2.shape}"
            
            # Pixel-level comparison
            if np.array_equal(img1, img2):
                return True, "Identical (pixel-perfect)"
            else:
                # Calculate difference metrics
                diff = np.abs(img1.astype(float) - img2.astype(float))
                max_diff = np.max(diff)
                mean_diff = np.mean(diff)
                
                if max_diff <= 1 and mean_diff < 0.1:
                    return True, f"Identical (minor rounding: max_diff={max_diff}, mean_diff={mean_diff:.3f})"
                else:
                    return False, f"Pixel differences detected (max_diff={max_diff}, mean_diff={mean_diff:.2f})"
                
        except Exception as e:
            return False, f"Error comparing images: {str(e)}"
    
    def compare_json(self, original: Path, refactored: Path) -> Tuple[bool, str]:
        """
        Compare JSON files
        
        Returns:
            (is_identical, message)
        """
        try:
            with open(original) as f:
                data1 = json.load(f)
            with open(refactored) as f:
                data2 = json.load(f)
            
            if data1 == data2:
                return True, "Identical"
            else:
                return False, "JSON content differs"
                
        except Exception as e:
            return False, f"Error comparing JSON: {str(e)}"
    
    def compare_file(self, original: Path, refactored: Path, file_type: str = None) -> Tuple[bool, str]:
        """
        Compare two files based on type
        
        Args:
            original: Path to original file
            refactored: Path to refactored file
            file_type: 'csv', 'npz', 'image', 'json', or None for auto-detect
        
        Returns:
            (is_identical, message)
        """
        # Auto-detect file type if not specified
        if file_type is None:
            ext = original.suffix.lower()
            if ext == '.csv':
                file_type = 'csv'
            elif ext == '.npz':
                file_type = 'npz'
            elif ext in ['.png', '.jpg', '.jpeg', '.tif', '.tiff']:
                file_type = 'image'
            elif ext == '.json':
                file_type = 'json'
            else:
                return False, f"Unknown file type: {ext}"
        
        # Check files exist
        if not original.exists():
            return False, f"Original file not found: {original}"
        if not refactored.exists():
            return False, f"Refactored file not found: {refactored}"
        
        # Compare based on type
        if file_type == 'csv':
            return self.compare_csv(original, refactored)
        elif file_type == 'npz':
            return self.compare_npz(original, refactored)
        elif file_type == 'image':
            return self.compare_images(original, refactored)
        elif file_type == 'json':
            return self.compare_json(original, refactored)
        else:
            return False, f"Unsupported file type: {file_type}"
    
    def compare_directory(self, original_dir: Path, refactored_dir: Path) -> Dict[str, Any]:
        """
        Compare all matching files in two directories
        
        Returns:
            Dict with summary statistics and detailed results
        """
        original_dir = Path(original_dir)
        refactored_dir = Path(refactored_dir)
        
        # Find all files in original directory
        original_files = list(original_dir.rglob('*'))
        original_files = [f for f in original_files if f.is_file()]
        
        results = {
            'total_files': 0,
            'compared_files': 0,
            'identical': 0,
            'different': 0,
            'errors': 0,
            'details': []
        }
        
        for orig_file in original_files:
            # Get relative path
            rel_path = orig_file.relative_to(original_dir)
            refactored_file = refactored_dir / rel_path
            
            results['total_files'] += 1
            
            # Check if corresponding file exists
            if not refactored_file.exists():
                results['errors'] += 1
                results['details'].append({
                    'file': str(rel_path),
                    'status': 'missing',
                    'message': 'File not found in refactored output'
                })
                self.log(f"❌ {rel_path}: Missing in refactored output")
                continue
            
            # Compare files
            is_identical, message = self.compare_file(orig_file, refactored_file)
            results['compared_files'] += 1
            
            if is_identical:
                results['identical'] += 1
                results['details'].append({
                    'file': str(rel_path),
                    'status': 'identical',
                    'message': message
                })
                self.log(f"✅ {rel_path}: {message}")
            else:
                results['different'] += 1
                results['details'].append({
                    'file': str(rel_path),
                    'status': 'different',
                    'message': message
                })
                self.log(f"❌ {rel_path}: {message}")
        
        return results
    
    def print_summary(self, results: Dict[str, Any]):
        """Print summary of validation results"""
        print("\n" + "="*70)
        print("VALIDATION SUMMARY")
        print("="*70)
        print(f"Total files found: {results['total_files']}")
        print(f"Files compared: {results['compared_files']}")
        print(f"✅ Identical: {results['identical']}")
        print(f"❌ Different: {results['different']}")
        print(f"⚠️  Errors: {results['errors']}")
        
        if results['identical'] == results['compared_files'] and results['errors'] == 0:
            print("\n🎉 ALL OUTPUTS IDENTICAL - Refactoring preserved logic 100%")
            return True
        else:
            print("\n⚠️  VALIDATION FAILED - Some outputs differ")
            return False


def main():
    parser = argparse.ArgumentParser(
        description="Validate outputs between original and refactored code"
    )
    
    parser.add_argument('--csv', nargs=2, metavar=('ORIGINAL', 'REFACTORED'),
                       help='Compare two CSV files')
    parser.add_argument('--npz', nargs=2, metavar=('ORIGINAL', 'REFACTORED'),
                       help='Compare two NPZ files')
    parser.add_argument('--image', nargs=2, metavar=('ORIGINAL', 'REFACTORED'),
                       help='Compare two image files')
    parser.add_argument('--json', nargs=2, metavar=('ORIGINAL', 'REFACTORED'),
                       help='Compare two JSON files')
    parser.add_argument('--directory', nargs=2, metavar=('ORIGINAL_DIR', 'REFACTORED_DIR'),
                       help='Compare all files in two directories')
    parser.add_argument('--quiet', action='store_true',
                       help='Suppress detailed output')
    
    args = parser.parse_args()
    
    validator = OutputValidator(verbose=not args.quiet)
    
    if args.csv:
        is_identical, message = validator.compare_csv(Path(args.csv[0]), Path(args.csv[1]))
        print(f"CSV comparison: {'✅ IDENTICAL' if is_identical else '❌ DIFFERENT'}")
        print(f"  {message}")
        sys.exit(0 if is_identical else 1)
    
    elif args.npz:
        is_identical, message = validator.compare_npz(Path(args.npz[0]), Path(args.npz[1]))
        print(f"NPZ comparison: {'✅ IDENTICAL' if is_identical else '❌ DIFFERENT'}")
        print(f"  {message}")
        sys.exit(0 if is_identical else 1)
    
    elif args.image:
        is_identical, message = validator.compare_images(Path(args.image[0]), Path(args.image[1]))
        print(f"Image comparison: {'✅ IDENTICAL' if is_identical else '❌ DIFFERENT'}")
        print(f"  {message}")
        sys.exit(0 if is_identical else 1)
    
    elif args.json:
        is_identical, message = validator.compare_json(Path(args.json[0]), Path(args.json[1]))
        print(f"JSON comparison: {'✅ IDENTICAL' if is_identical else '❌ DIFFERENT'}")
        print(f"  {message}")
        sys.exit(0 if is_identical else 1)
    
    elif args.directory:
        print(f"Comparing directories:")
        print(f"  Original: {args.directory[0]}")
        print(f"  Refactored: {args.directory[1]}")
        print()
        
        results = validator.compare_directory(Path(args.directory[0]), Path(args.directory[1]))
        success = validator.print_summary(results)
        sys.exit(0 if success else 1)
    
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
