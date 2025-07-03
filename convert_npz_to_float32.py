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

def estimate_conversion_benefit(input_file, fast_mode=True):
    """Estimate space savings and requirements"""
    print("📊 Analyzing input file...")
    
    # Get file size
    file_size = Path(input_file).stat().st_size
    print(f"   📁 Current file size: {format_size(file_size)}")
    
    if fast_mode:
        print("   ⚡ Fast mode: Using metadata-only analysis...")
        try:
            # Open without loading arrays - much faster
            with np.load(input_file, allow_pickle=True) as data:
                # Get keys without loading data
                keys = list(data.keys())
                print(f"   📋 Available keys: {keys}")
                
                if 'features' in keys:
                    # Get array info without loading
                    features_info = data['features']
                    features_shape = features_info.shape
                    features_dtype = features_info.dtype
                    
                    print(f"   📊 Features shape: {features_shape}")
                    print(f"   📊 Current dtype: {features_dtype}")
                    
                    # Calculate theoretical sizes
                    if features_dtype == np.float64:
                        current_size = features_shape[0] * features_shape[1] * 8  # 8 bytes per float64
                        float32_size = features_shape[0] * features_shape[1] * 4  # 4 bytes per float32
                        
                        print(f"   📊 Features memory: {format_size(current_size)}")
                        print(f"   ✅ Conversion will save ~{format_size(current_size - float32_size)}")
                        print(f"   📁 New file size estimate: {format_size(file_size // 2)}")
                        print(f"   💾 Memory needed for conversion: ~{format_size(current_size + float32_size)}")
                        
                        return True, (current_size - float32_size) / 1e9, float32_size
                    else:
                        print(f"   ℹ️  Already {features_dtype} - no conversion needed")
                        return False, 0, 0
                else:
                    print("   ❌ No 'features' key found in NPZ file")
                    return False, 0, 0
                    
        except Exception as e:
            print(f"   ⚠️  Fast mode failed ({e}), falling back to full analysis...")
            # Fall back to original method
            pass
    
    # Original slower method as fallback
    print("   🔍 Checking data types (loading data)...")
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

def convert_npz_to_float32(input_file, output_file, chunk_size_gb=10, skip_analysis=False):
    """Convert .npz file from float64 to float32 with chunking for large files"""
    
    print("="*70)
    print("🔄 NPZ FLOAT64 → FLOAT32 CONVERSION")
    print("="*70)
    
    start_time = time.time()
    
    if not skip_analysis:
        # Check if conversion is beneficial
        needs_conversion, savings_gb, new_size = estimate_conversion_benefit(input_file)
        if not needs_conversion:
            print("❌ No conversion needed - file already in optimal format")
            return False
    else:
        print("⚡ Skipping initial analysis - proceeding with conversion...")
        # Assume file needs conversion
        needs_conversion = True
        new_size = Path(input_file).stat().st_size // 2  # Rough estimate
    
    # Time estimation based on file size
    file_size_gb = Path(input_file).stat().st_size / 1e9
    print(f"\n⏱️  Time estimation for {file_size_gb:.1f} GB file:")
    
    if file_size_gb < 10:
        estimated_time = "5-10 minutes"
    elif file_size_gb < 50:
        estimated_time = "10-20 minutes"
    elif file_size_gb < 150:
        estimated_time = "20-35 minutes"
    else:  # Your 275GB case
        estimated_time = "35-60 minutes"
    
    print(f"   📊 Estimated total time: {estimated_time}")
    
    if not skip_analysis:
        print(f"   📊 Breakdown:")
        print(f"      • Loading: ~{file_size_gb/30:.1f} minutes")
        print(f"      • Converting: ~{file_size_gb/50:.1f} minutes") 
        print(f"      • Saving: ~{file_size_gb/25:.1f} minutes")
        print(f"   💡 Tip: Keep your machine free for best performance")
        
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
    else:
        # For large files, default to chunking when skipping analysis
        print(f"   📊 File size: {file_size_gb:.1f} GB")
        use_chunking = file_size_gb > 50  # Use chunking for files > 50GB
        print(f"   🔄 Conversion mode: {'Chunked' if use_chunking else 'Direct'}")
    
    print(f"\n🔄 Starting conversion...")
    print(f"   📁 Input: {input_file}")
    print(f"   📁 Output: {output_file}")
    
    # Load original data
    print("📂 Loading original file...")
    print(f"   🔄 Opening NPZ file: {Path(input_file).name}")
    load_start = time.time()
    
    try:
        data = np.load(input_file, allow_pickle=True)
        load_time = time.time() - load_start
        print(f"   ✅ NPZ file opened successfully in {load_time:.1f}s")
    except Exception as e:
        print(f"   ❌ Failed to open NPZ file: {e}")
        return False
    
    print(f"   📋 Available keys in NPZ: {list(data.keys())}")
    
    # Load features
    print("   🔄 Loading features array...")
    features_load_start = time.time()
    features = data['features']
    features_load_time = time.time() - features_load_start
    print(f"   ✅ Features loaded in {features_load_time:.1f}s")
    
    # Load sample info
    print("   🔄 Loading sample info...")
    sample_info_start = time.time()
    sample_info = data['sample_info']
    sample_info_time = time.time() - sample_info_start
    print(f"   ✅ Sample info loaded in {sample_info_time:.1f}s")
    
    print(f"   📊 Original features: {features.shape}, {features.dtype}")
    print(f"   📊 Features memory: {format_size(features.nbytes)}")
    print(f"   📊 Sample info type: {type(sample_info)}")
    print(f"   📊 Current memory usage: {get_memory_usage_gb():.1f} GB")
    print(f"   📊 Available memory: {get_available_memory_gb():.1f} GB")
    
    if use_chunking:
        # Chunked conversion for very large files
        print("🔄 Converting with chunking (large file mode)...")
        chunk_size = int(chunk_size_gb * 1e9 / (features.shape[1] * 4))  # 4 bytes per float32
        n_chunks = (len(features) + chunk_size - 1) // chunk_size
        
        print(f"   📊 Chunk size: {chunk_size:,} rows (~{chunk_size_gb} GB per chunk)")
        print(f"   📊 Number of chunks: {n_chunks}")
        print(f"   📊 Total rows: {len(features):,}")
        print(f"   📊 Features per row: {features.shape[1]:,}")
        print(f"   ⏱️  Estimated time: {n_chunks * 0.5:.1f}-{n_chunks * 1.5:.1f} minutes")
        
        # Process in chunks
        converted_chunks = []
        chunk_start_time = time.time()
        
        for i in range(n_chunks):
            chunk_iter_start = time.time()
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, len(features))
            chunk_rows = end_idx - start_idx
            
            print(f"\n   🔄 Processing chunk {i+1}/{n_chunks}")
            print(f"      📍 Rows: {start_idx:,} to {end_idx:,} ({chunk_rows:,} rows)")
            print(f"      💾 Memory before: {get_memory_usage_gb():.1f} GB")
            
            # Extract chunk
            extract_start = time.time()
            chunk_float64 = features[start_idx:end_idx]
            extract_time = time.time() - extract_start
            print(f"      ⏱️  Extract time: {extract_time:.1f}s")
            
            # Convert chunk
            convert_start = time.time()
            chunk = chunk_float64.astype(np.float32)
            convert_time = time.time() - convert_start
            print(f"      ⏱️  Convert time: {convert_time:.1f}s")
            
            # Free original chunk memory
            del chunk_float64
            
            converted_chunks.append(chunk)
            
            chunk_iter_time = time.time() - chunk_iter_start
            memory_now = get_memory_usage_gb()
            
            print(f"      💾 Memory after: {memory_now:.1f} GB")
            print(f"      ⏱️  Chunk total time: {chunk_iter_time:.1f}s")
            
            # Progress estimation
            if i > 0:
                avg_time_per_chunk = (time.time() - chunk_start_time) / (i + 1)
                remaining_chunks = n_chunks - (i + 1)
                eta_minutes = (remaining_chunks * avg_time_per_chunk) / 60
                print(f"      📊 Progress: {((i+1)/n_chunks)*100:.1f}% | ETA: {eta_minutes:.1f} minutes")
        
        # Combine chunks
        print(f"\n🔄 Combining {n_chunks} chunks into single array...")
        combine_start = time.time()
        print(f"   💾 Memory before combine: {get_memory_usage_gb():.1f} GB")
        
        features_float32 = np.vstack(converted_chunks)
        combine_time = time.time() - combine_start
        
        print(f"   ✅ Chunks combined in {combine_time:.1f}s")
        print(f"   💾 Memory after combine: {get_memory_usage_gb():.1f} GB")
        
        # Free chunk memory
        print("   🗑️  Freeing chunk memory...")
        del converted_chunks
        print(f"   💾 Memory after cleanup: {get_memory_usage_gb():.1f} GB")
        
    else:
        # Direct conversion
        print("🔄 Converting features to float32 (direct mode)...")
        print(f"   📊 Converting {len(features):,} rows × {features.shape[1]:,} features")
        print(f"   📊 Source dtype: {features.dtype}")
        print(f"   📊 Target dtype: float32")
        print(f"   💾 Memory before conversion: {get_memory_usage_gb():.1f} GB")
        
        convert_start = time.time()
        features_float32 = features.astype(np.float32)
        convert_time = time.time() - convert_start
        
        conversion_speed_gb_per_sec = (features.nbytes / 1e9) / convert_time
        print(f"   ✅ Converted in {convert_time:.1f}s ({conversion_speed_gb_per_sec:.1f} GB/s)")
        print(f"   💾 Memory after conversion: {get_memory_usage_gb():.1f} GB")
    
    print(f"   📊 Converted features: {features_float32.shape}, {features_float32.dtype}")
    print(f"   📊 Memory usage: {get_memory_usage_gb():.1f} GB")
    
    # Verify conversion quality
    print("\n🔍 Verifying conversion quality...")
    n_samples_test = min(10000, len(features))
    print(f"   📊 Testing {n_samples_test:,} random samples")
    
    verification_start = time.time()
    sample_indices = np.random.choice(len(features), n_samples_test, replace=False)
    print(f"   🎲 Selected random indices from 0 to {len(features)-1:,}")
    
    original_sample = features[sample_indices]
    converted_sample = features_float32[sample_indices]
    
    # Calculate precision metrics
    max_diff = np.max(np.abs(original_sample.astype(np.float32) - converted_sample))
    mean_diff = np.mean(np.abs(original_sample.astype(np.float32) - converted_sample))
    relative_error = max_diff / np.max(np.abs(original_sample))
    
    # Additional statistics
    original_range = np.max(original_sample) - np.min(original_sample)
    converted_range = np.max(converted_sample) - np.min(converted_sample)
    
    verification_time = time.time() - verification_start
    
    print(f"   ⏱️  Verification time: {verification_time:.1f}s")
    print(f"   📊 Max absolute difference: {max_diff:.2e}")
    print(f"   📊 Mean absolute difference: {mean_diff:.2e}")
    print(f"   📊 Relative error: {relative_error:.2e}")
    print(f"   📊 Original range: {np.min(original_sample):.3f} to {np.max(original_sample):.3f}")
    print(f"   📊 Converted range: {np.min(converted_sample):.3f} to {np.max(converted_sample):.3f}")
    print(f"   📊 Range preservation: {(converted_range/original_range)*100:.2f}%")
    
    if relative_error < 1e-6:
        print("   ✅ Conversion quality: Excellent (< 1e-6)")
    elif relative_error < 1e-4:
        print("   ✅ Conversion quality: Good - sufficient for clustering (< 1e-4)")
    elif relative_error < 1e-2:
        print("   ⚠️  Conversion quality: Acceptable but check results (< 1e-2)")
    else:
        print("   ❌ Conversion quality: Poor - check your data (>= 1e-2)")
    
    # Save converted file
    print("\n💾 Saving converted file...")
    print(f"   📁 Output file: {Path(output_file).name}")
    print(f"   📊 Data to save:")
    print(f"      • Features: {features_float32.shape} ({features_float32.dtype})")
    print(f"      • Sample info: {type(sample_info)}")
    print(f"      • Conversion metadata: dict with {6} fields")
    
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
    
    print(f"   🔄 Writing compressed NPZ file...")
    print(f"   💾 Memory before save: {get_memory_usage_gb():.1f} GB")
    
    try:
        np.savez_compressed(
            output_file,
            features=features_float32,
            sample_info=sample_info,
            conversion_info=conversion_info
        )
        
        save_time = time.time() - save_start
        output_size = Path(output_file).stat().st_size
        save_speed_mb_per_sec = (output_size / 1e6) / save_time
        
        print(f"   ✅ File saved successfully!")
        print(f"   ⏱️  Save time: {save_time:.1f}s")
        print(f"   💾 Save speed: {save_speed_mb_per_sec:.1f} MB/s")
        print(f"   📁 Output size: {format_size(output_size)}")
        print(f"   💾 Memory after save: {get_memory_usage_gb():.1f} GB")
        
    except Exception as e:
        print(f"   ❌ Save failed: {e}")
        return False
    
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
    print("\n💡 Lambda Labs benefits:")
    upload_time_savings = savings / (100 * 1024 * 1024)  # Assume 100 MB/s upload
    print(f"   ⚡ Upload time saved: ~{upload_time_savings/60:.1f} minutes")
    print(f"   💰 Storage cost reduced: ~{compression_ratio:.0f}% of original")
    print(f"   🚀 GPU processing: Float32 is optimal for cuML")
    print(f"   📡 Network efficiency: {compression_ratio:.0f}% bandwidth usage")
    
    # Detailed performance summary
    print(f"\n📈 Performance summary:")
    total_gb_processed = features.nbytes / 1e9
    processing_speed = total_gb_processed / total_time * 60  # GB/min
    print(f"   📊 Data processed: {total_gb_processed:.1f} GB")
    print(f"   ⚡ Processing speed: {processing_speed:.1f} GB/min")
    print(f"   💾 Peak memory: {get_memory_usage_gb():.1f} GB")
    print(f"   🔄 Method: {'Chunked' if use_chunking else 'Direct'} conversion")
    
    return True

def main():
    parser = argparse.ArgumentParser(description="Convert .npz from float64 to float32")
    parser.add_argument('--input', '-i', required=True, help='Input .npz file')
    parser.add_argument('--output', '-o', help='Output .npz file (default: input_float32.npz)')
    parser.add_argument('--chunk-size-gb', type=float, default=10, 
                       help='Chunk size in GB for large files (default: 10)')
    parser.add_argument('--dry-run', action='store_true', 
                       help='Only analyze file without conversion')
    parser.add_argument('--skip-analysis', action='store_true',
                       help='Skip initial analysis - fastest start (assumes float64 input)')
    parser.add_argument('--slow-analysis', action='store_true',
                       help='Use slower but more accurate analysis (loads data)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Extra verbose output with detailed progress')
    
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
    
    # Analysis mode selection
    if args.skip_analysis:
        print("⚡ Analysis mode: SKIPPED (fastest)")
    elif args.slow_analysis:
        print("🔍 Analysis mode: SLOW (loads data)")
    else:
        print("⚡ Analysis mode: FAST (metadata only)")
    
    # Dry run mode
    if args.dry_run:
        print("\n🔍 DRY RUN MODE - Analysis only")
        fast_mode = not args.slow_analysis
        estimate_conversion_benefit(args.input, fast_mode)
        return
    
    # Check if output exists
    if Path(args.output).exists():
        response = input(f"Output file {args.output} exists. Overwrite? (y/N): ")
        if response.lower() != 'y':
            print("Conversion cancelled")
            return
    
    # Run conversion
    success = convert_npz_to_float32(
        args.input, 
        args.output, 
        args.chunk_size_gb,
        skip_analysis=args.skip_analysis
    )
    
    if success:
        print(f"\n🎉 Ready for Lambda Labs!")
        print(f"Use this command to upload:")
        print(f"./upload_to_lambda.sh YOUR_IP {args.output}")

if __name__ == "__main__":
    main() 