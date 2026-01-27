#!/usr/bin/env python3
"""
Test Phase 3 utilities

Validates:
1. Config loader (legacy and YAML modes)
2. GPU manager (detection and info)
3. Logger (file and console)
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from c3pro_mil.utils import Config, GPUManager, setup_logger, get_logger

# Add root to path for legacy config
sys.path.insert(0, str(Path(__file__).parent.parent))
import config as legacy_config


def test_config_loader():
    """Test config_loader.py"""
    print("\n" + "=" * 60)
    print("Testing Config Loader")
    print("=" * 60)
    
    # Test 1: Legacy mode
    print("\n1. Testing from_legacy()...")
    cfg = Config.from_legacy()
    
    # Verify key attributes match
    assert cfg.BASE_DIR == legacy_config.BASE_DIR, "BASE_DIR mismatch"
    assert cfg.MODELS_DIR == legacy_config.MODELS_DIR, "MODELS_DIR mismatch"
    assert cfg.PATCH_SIZE == legacy_config.PATCH_SIZE, "PATCH_SIZE mismatch"
    assert cfg.BATCH_SIZE == legacy_config.BATCH_SIZE, "BATCH_SIZE mismatch"
    assert cfg.FEATURE_DIM == legacy_config.FEATURE_DIM, "FEATURE_DIM mismatch"
    assert cfg.N_NEIGHBORS == legacy_config.N_NEIGHBORS, "N_NEIGHBORS mismatch"
    
    print("   ✓ All legacy attributes match")
    print(f"   BASE_DIR: {cfg.BASE_DIR}")
    print(f"   MODELS_DIR: {cfg.MODELS_DIR}")
    print(f"   PATCH_SIZE: {cfg.PATCH_SIZE}")
    print(f"   BATCH_SIZE: {cfg.BATCH_SIZE}")
    
    # Test 2: Directory setup
    print("\n2. Testing setup_directories()...")
    try:
        cfg.setup_directories()
        print("   ✓ Directories created successfully")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 3: to_dict()
    print("\n3. Testing to_dict()...")
    config_dict = cfg.to_dict()
    assert 'BASE_DIR' in config_dict, "BASE_DIR not in dict"
    assert 'PATCH_SIZE' in config_dict, "PATCH_SIZE not in dict"
    print(f"   ✓ Config dict has {len(config_dict)} keys")
    
    # Test 4: save_yaml() and from_yaml() (skip if PyYAML not installed)
    print("\n4. Testing YAML save/load...")
    try:
        test_yaml = Path('test_config.yaml')
        cfg.save_yaml(test_yaml)
        print(f"   ✓ Saved to {test_yaml}")
        
        cfg2 = Config.from_yaml(test_yaml)
        assert cfg2.PATCH_SIZE == cfg.PATCH_SIZE, "PATCH_SIZE mismatch after reload"
        print("   ✓ Loaded from YAML successfully")
        
        # Cleanup
        test_yaml.unlink()
    except ImportError as e:
        print(f"   ⚠ YAML tests skipped: PyYAML not installed")
        print("   (Optional feature - not required for Phase 3 completion)")
    
    print("\n✅ Config Loader: ALL TESTS PASSED")
    return True


def test_gpu_manager():
    """Test gpu_manager.py"""
    print("\n" + "=" * 60)
    print("Testing GPU Manager")
    print("=" * 60)
    
    # Test 1: GPU detection
    print("\n1. Testing GPU detection...")
    gpu = GPUManager()
    print(f"   GPU available: {gpu.available}")
    print(f"   Number of GPUs: {gpu.n_gpus}")
    print(f"   Total memory: {gpu.memory_gb}GB")
    print("   ✓ Detection completed")
    
    # Test 2: GPU info
    if gpu.available:
        print("\n2. Testing GPU info...")
        gpu.print_info()
        print("   ✓ GPU info retrieved")
        
        # Test 3: Memory info
        print("\n3. Testing memory info...")
        used, total, free = gpu.get_memory_info()
        print(f"   Used: {used/1e9:.1f}GB")
        print(f"   Total: {total/1e9:.1f}GB")
        print(f"   Free: {free/1e9:.1f}GB")
        print("   ✓ Memory info retrieved")
        
        # Test 4: Cleanup
        print("\n4. Testing cleanup...")
        gpu.cleanup()
        print("   ✓ Cleanup completed")
    else:
        print("\n   ⚠ GPU not available, skipping GPU-specific tests")
    
    # Test 5: Legacy functions
    print("\n5. Testing legacy functions...")
    from c3pro_mil.utils.gpu_manager import detect_gpu, cleanup_gpu
    available = detect_gpu()
    print(f"   detect_gpu(): {available}")
    cleanup_gpu()
    print("   ✓ Legacy functions work")
    
    print("\n✅ GPU Manager: ALL TESTS PASSED")
    return True


def test_logger():
    """Test logger.py"""
    print("\n" + "=" * 60)
    print("Testing Logger")
    print("=" * 60)
    
    # Test 1: Setup logger
    print("\n1. Testing setup_logger()...")
    log_file = Path('test_logs/test.log')
    logger = setup_logger('test_module', log_file=log_file)
    
    logger.info("Test info message")
    logger.warning("Test warning message")
    logger.debug("Test debug message (should not appear)")
    
    print("   ✓ Logger created and messages logged")
    
    # Verify log file created
    assert log_file.exists(), "Log file not created"
    print(f"   ✓ Log file created: {log_file}")
    
    # Test 2: get_logger
    print("\n2. Testing get_logger()...")
    logger2 = get_logger('test_module')
    assert logger2 is logger, "Should return same logger"
    print("   ✓ get_logger() returns existing logger")
    
    # Test 3: LoggerContext
    print("\n3. Testing LoggerContext...")
    import logging
    from c3pro_mil.utils.logger import LoggerContext
    
    original_level = logger.level
    with LoggerContext('test_module', level=logging.DEBUG):
        logger.debug("This should appear in debug mode")
        assert logger.level == logging.DEBUG, "Level not changed"
    
    assert logger.level == original_level, "Level not restored"
    print("   ✓ LoggerContext works correctly")
    
    # Test 4: Utility functions
    print("\n4. Testing utility functions...")
    from c3pro_mil.utils.logger import (
        create_timestamped_log, 
        log_progress,
        log_system_info
    )
    
    ts_log = create_timestamped_log('test', Path('test_logs'))
    assert ts_log.exists() or ts_log.parent.exists(), "Timestamped log dir not created"
    print(f"   ✓ Timestamped log: {ts_log.name}")
    
    log_progress(logger, 50, 100, "Processing")
    print("   ✓ log_progress() works")
    
    log_system_info(logger)
    print("   ✓ log_system_info() works")
    
    # Cleanup
    import shutil
    if Path('test_logs').exists():
        shutil.rmtree('test_logs')
    
    print("\n✅ Logger: ALL TESTS PASSED")
    return True


def main():
    """Run all tests"""
    print("\n" + "=" * 60)
    print("PHASE 3 UTILITIES VALIDATION")
    print("=" * 60)
    
    results = {
        'config_loader': False,
        'gpu_manager': False,
        'logger': False
    }
    
    # Run tests
    try:
        results['config_loader'] = test_config_loader()
    except Exception as e:
        print(f"\n❌ Config Loader FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        results['gpu_manager'] = test_gpu_manager()
    except Exception as e:
        print(f"\n❌ GPU Manager FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        results['logger'] = test_logger()
    except Exception as e:
        print(f"\n❌ Logger FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    for name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{name:20s}: {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 ALL PHASE 3 TESTS PASSED")
        print("=" * 60)
        print("\nPhase 3 utilities are ready for use!")
        print("\nNext steps:")
        print("1. Commit Phase 3 changes")
        print("2. Proceed to Phase 4 (QuPath script wrappers)")
        return 0
    else:
        print("⚠️  SOME TESTS FAILED")
        print("=" * 60)
        print("\nPlease fix failing tests before proceeding.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
