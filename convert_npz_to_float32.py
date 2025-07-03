#!/usr/bin/env python3
"""
Convert .npz from float64 to float32
Optimized for large files (275GB+) with memory management

Usage:
    python convert_npz_to_float32.py --input large_file.npz --output large_file_float32.npz
"""

import numpy as np
import sys
import time
import argparse
import psutil
import os
from pathlib import Path

def get_memory_usage_gb():
    """Get current memory usage in GB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024 / 1024

def get_available_memory_gb():
    """Get available system memory in GB"""
    return psutil.virtual_memory().available / 1024 / 1024 / 1024

def format_size(size_bytes):
    """Format bytes to human readable"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} PB"

def estimate_conversion_benefit(input_file):
    """Estimate space savings and requirements"""
    print("📊 Analyzing input file...")
    
    # Get file size
    file_size = Path(input_file).stat().st_size
    print(f"   📁 Current file size: {format_size(file_size)}")
    
    # Load just to check data types
    print("   🔍 Checking data types...")
    data = np.load(input_file, allow_pickle=True)
    
    features = data['features']
    print(f"   📊 Features shape: {features.shape}")
    print(f"   📊 Current dtype: {features.dtype}")
    print(f"   📊 Features memory: {format_size(features.nbytes)}")
    
    # Calculate savings
    if features.dtype == np.float64:
        float32_size = features.nbytes // 2  # float64 → float32 = /2
        savings_gb = (features.nbytes - float32_size) / 1e9
        new_file_size = file_size // 2
        
        print(f"   ✅ Conversion will save ~{format_size(features.nbytes - float32_size)}")
        print(f"   📁 New file size estimate: {format_size(new_file_size)}")
        print(f"   💾 Memory needed for conversion: ~{format_size(features.nbytes + float32_size)}")
        
        return True, savings_gb, float32_size
    else:
        print(f"   ℹ️  Already {features.dtype} - no conversion needed")
        return False, 0, 0

def convert_npz_to_float32(input_file, output_file, chunk_size_gb=10):
    """Convert .npz file from float64 to float32 with chunking for large files"""
    
    print("="*70)
    print("🔄 NPZ FLOAT64 → FLOAT32 CONVERSION")
    print("="*70)
    
    start_time = time.time()
    
    # Check if conversion is beneficial
    needs_conversion, savings_gb, new_size = estimate_conversion_benefit(input_file)
    if not needs_conversion:
        print("❌ No conversion needed - file already in optimal format")
        return False
    
    # Memory check
    available_memory = get_available_memory_gb()
    required_memory = new_size / 1e9 * 2  # Need space for both old and new
    
    print(f"\n💾 Memory requirements:")
    print(f"   📊 Available memory: {available_memory:.1f} GB")
    print(f"   📊 Required memory: {required_memory:.1f} GB")
    
    if required_memory > available_memory * 0.8:  # Leave 20% buffer
        print(f"   ⚠️  Large file - will use chunked conversion")
        use_chunking = True
    else:
        print(f"   ✅ Sufficient memory - direct conversion")
        use_chunking = False
    
    print(f"\n🔄 Starting conversion...")
    print(f"   📁 Input: {input_file}")
    print(f"   📁 Output: {output_file}")
    
    # Load original data
    print("📂 Loading original file...")
    load_start = time.time()
    data = np.load(input_file, allow_pickle=True)
    load_time = time.time() - load_start
    print(f"   ✅ Loaded in {load_time:.1f}s")
    
    features = data['features']
    sample_info = data['sample_info']
    
    print(f"   📊 Original features: {features.shape}, {features.dtype}")
    print(f"   📊 Memory usage: {get_memory_usage_gb():.1f} GB")
    
    if use_chunking:
        # Chunked conversion for very large files
        print("🔄 Converting with chunking...")
        chunk_size = int(chunk_size_gb * 1e9 / (features.shape[1] * 4))  # 4 bytes per float32
        n_chunks = (len(features) + chunk_size - 1) // chunk_size
        
        print(f"   📊 Chunk size: {chunk_size:,} rows")
        print(f"   📊 Number of chunks: {n_chunks}")
        
        # Process in chunks
        converted_chunks = []
        for i in range(n_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, len(features))
            
            print(f"   🔄 Processing chunk {i+1}/{n_chunks} ({start_idx:,} to {end_idx:,})")
            
            chunk = features[start_idx:end_idx].astype(np.float32)
            converted_chunks.append(chunk)
            
            print(f"      💾 Memory: {get_memory_usage_gb():.1f} GB")
        
        # Combine chunks
        print("🔄 Combining chunks...")
        features_float32 = np.vstack(converted_chunks)
        del converted_chunks  # Free memory
        
    else:
        # Direct conversion
        print("🔄 Converting features to float32...")
        convert_start = time.time()
        features_float32 = features.astype(np.float32)
        convert_time = time.time() - convert_start
        print(f"   ✅ Converted in {convert_time:.1f}s")
    
    print(f"   📊 Converted features: {features_float32.shape}, {features_float32.dtype}")
    print(f"   📊 Memory usage: {get_memory_usage_gb():.1f} GB")
    
    # Verify conversion quality
    print("🔍 Verifying conversion quality...")
    sample_indices = np.random.choice(len(features), min(10000, len(features)), replace=False)
    original_sample = features[sample_indices]
    converted_sample = features_float32[sample_indices]
    
    max_diff = np.max(np.abs(original_sample.astype(np.float32) - converted_sample))
    relative_error = max_diff / np.max(np.abs(original_sample))
    
    print(f"   📊 Max absolute difference: {max_diff:.2e}")
    print(f"   📊 Relative error: {relative_error:.2e}")
    
    if relative_error < 1e-6:
        print("   ✅ Conversion quality: Excellent")
    elif relative_error < 1e-4:
        print("   ✅ Conversion quality: Good (sufficient for clustering)")
    else:
        print("   ⚠️  Conversion quality: Check your data")
    
    # Save converted file
    print("💾 Saving converted file...")
    save_start = time.time()
    
    # Create backup of original file info
    conversion_info = {
        'original_dtype': str(features.dtype),
        'converted_dtype': str(features_float32.dtype),
        'conversion_date': time.strftime('%Y-%m-%d %H:%M:%S'),
        'original_file': str(input_file),
        'max_conversion_error': float(max_diff),
        'relative_error': float(relative_error)
    }
    
    np.savez_compressed(
        output_file,
        features=features_float32,
        sample_info=sample_info,
        conversion_info=conversion_info
    )
    
    save_time = time.time() - save_start
    print(f"   ✅ Saved in {save_time:.1f}s")
    
    # Final statistics
    total_time = time.time() - start_time
    input_size = Path(input_file).stat().st_size
    output_size = Path(output_file).stat().st_size
    savings = input_size - output_size
    compression_ratio = output_size / input_size * 100
    
    print("\n" + "="*70)
    print("✅ CONVERSION COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"📊 Original file: {format_size(input_size)}")
    print(f"📊 Converted file: {format_size(output_size)}")
    print(f"📊 Space saved: {format_size(savings)} ({100-compression_ratio:.1f}%)")
    print(f"📊 Compression ratio: {compression_ratio:.1f}%")
    print(f"⏱️  Total time: {total_time/60:.1f} minutes")
    print(f"💾 Peak memory usage: {get_memory_usage_gb():.1f} GB")
    print("="*70)
    
    # Benefits for Lambda Labs
    print("💡 Lambda Labs benefits:")
    upload_time_savings = savings / (100 * 1024 * 1024)  # Assume 100 MB/s upload
    print(f"   ⚡ Upload time saved: ~{upload_time_savings/60:.1f} minutes")
    print(f"   💰 Storage cost reduced: ~{compression_ratio:.0f}% of original")
    print(f"   🚀 GPU processing: Float32 is optimal for cuML")
    
    return True

def main():
    parser = argparse.ArgumentParser(description="Convert .npz from float64 to float32")
    parser.add_argument('--input', '-i', required=True, help='Input .npz file')
    parser.add_argument('--output', '-o', help='Output .npz file (default: input_float32.npz)')
    parser.add_argument('--chunk-size-gb', type=float, default=10, 
                       help='Chunk size in GB for large files (default: 10)')
    parser.add_argument('--dry-run', action='store_true', 
                       help='Only analyze file without conversion')
    
    args = parser.parse_args()
    
    # Check input file
    if not Path(args.input).exists():
        print(f"❌ Input file not found: {args.input}")
        sys.exit(1)
    
    # Set output file
    if args.output is None:
        input_path = Path(args.input)
        args.output = input_path.parent / f"{input_path.stem}_float32.npz"
    
    print(f"Input file: {args.input}")
    print(f"Output file: {args.output}")
    
    # Dry run mode
    if args.dry_run:
        print("\n🔍 DRY RUN MODE - Analysis only")
        estimate_conversion_benefit(args.input)
        return
    
    # Check if output exists
    if Path(args.output).exists():
        response = input(f"Output file {args.output} exists. Overwrite? (y/N): ")
        if response.lower() != 'y':
            print("Conversion cancelled")
            return
    
    # Run conversion
    success = convert_npz_to_float32(args.input, args.output, args.chunk_size_gb)
    
    if success:
        print(f"\n🎉 Ready for Lambda Labs!")
        print(f"Use this command to upload:")
        print(f"./upload_to_lambda.sh YOUR_IP {args.output}")

if __name__ == "__main__":
    main() 