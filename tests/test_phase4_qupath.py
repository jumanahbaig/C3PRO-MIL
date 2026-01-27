#!/usr/bin/env python3
"""
Test Phase 4: QuPath Script Wrappers

Validates:
1. QuPathRunner initialization
2. Script discovery
3. Dry-run execution
4. Method interfaces
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from c3pro_mil.pipeline.preprocessing.qupath_runner import QuPathRunner


def test_initialization():
    """Test QuPathRunner initialization"""
    print("\n" + "=" * 60)
    print("Testing QuPathRunner Initialization")
    print("=" * 60)
    
    print("\n1. Default initialization...")
    runner = QuPathRunner()
    print(f"   {runner}")
    print(f"   Script directory: {runner.script_dir}")
    print(f"   Scripts found: {len(runner.list_scripts())}")
    
    if runner.qupath_path:
        print(f"   ✓ QuPath found: {runner.qupath_path}")
        print(f"   ✓ Version: {runner.qupath_version}")
    else:
        print("   ⚠ QuPath not installed (expected - will use dry-run)")
    
    print("\n✅ Initialization: PASSED")
    return True


def test_script_discovery():
    """Test script discovery"""
    print("\n" + "=" * 60)
    print("Testing Script Discovery")
    print("=" * 60)
    
    runner = QuPathRunner()
    
    print("\n1. Listing all scripts...")
    scripts = runner.list_scripts()
    print(f"   Found {len(scripts)} scripts:")
    
    # Group by category
    project_scripts = [s for s in scripts if s.startswith('00')]
    detection_scripts = [s for s in scripts if s.startswith('01')]
    tiling_scripts = [s for s in scripts if s.startswith('02')]
    other_scripts = [s for s in scripts if not s[0].isdigit()]
    
    print(f"\n   Project setup (00*): {len(project_scripts)}")
    for s in project_scripts:
        print(f"      - {s}")
    
    print(f"\n   Cell detection (01*): {len(detection_scripts)}")
    for s in detection_scripts:
        print(f"      - {s}")
    
    print(f"\n   Tile export (02*): {len(tiling_scripts)}")
    for s in tiling_scripts:
        print(f"      - {s}")
    
    if other_scripts:
        print(f"\n   Other: {len(other_scripts)}")
        for s in other_scripts:
            print(f"      - {s}")
    
    # Verify expected scripts exist
    print("\n2. Verifying required scripts...")
    required_scripts = [
        '00_create_project.groovy',
        '01_he_stardist_cell_segmentation_cpu.groovy',
        '01_he_stardist_cell_segmentation_gpu.groovy',
        '02_he_wsubfolder_jpg_cell_tile_224x224_qupath.groovy'
    ]
    
    for script in required_scripts:
        if script in scripts:
            path = runner.get_script_path(script)
            print(f"   ✓ {script}")
            assert path.exists(), f"Script path doesn't exist: {path}"
        else:
            print(f"   ✗ {script} NOT FOUND")
            return False
    
    print("\n✅ Script Discovery: PASSED")
    return True


def test_dry_run_execution():
    """Test dry-run execution (no QuPath needed)"""
    print("\n" + "=" * 60)
    print("Testing Dry-Run Execution")
    print("=" * 60)
    
    runner = QuPathRunner(verbose=True)
    
    # Test 1: Create project
    print("\n1. Testing create_project (dry-run)...")
    try:
        result = runner.create_project(
            image_dir=Path('/test/images'),
            dry_run=True
        )
        print(f"   ✓ Command generated")
        print(f"   ✓ Expected project: {result}")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 2: Detect cells (GPU)
    print("\n2. Testing detect_cells GPU (dry-run)...")
    try:
        result = runner.detect_cells(
            project_path=Path('/test/project.qpproj'),
            model_path=Path('/test/model.pb'),
            use_gpu=True,
            dry_run=True
        )
        print(f"   ✓ Command generated (returncode: {result.returncode})")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 3: Detect cells (CPU)
    print("\n3. Testing detect_cells CPU (dry-run)...")
    try:
        result = runner.detect_cells(
            project_path=Path('/test/project.qpproj'),
            model_path=Path('/test/model.pb'),
            use_gpu=False,
            dry_run=True
        )
        print(f"   ✓ Command generated (returncode: {result.returncode})")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 4: Export tiles
    print("\n4. Testing export_tiles (dry-run)...")
    try:
        result = runner.export_tiles(
            project_path=Path('/test/project.qpproj'),
            output_dir=Path('/test/tiles'),
            dry_run=True
        )
        print(f"   ✓ Command generated (returncode: {result.returncode})")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 5: Import GeoJSON
    print("\n5. Testing import_geojson (dry-run)...")
    try:
        result = runner.import_geojson(
            project_path=Path('/test/project.qpproj'),
            dry_run=True
        )
        print(f"   ✓ Command generated (returncode: {result.returncode})")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 6: Export QC thumbnails
    print("\n6. Testing export_qc_thumbnails (dry-run)...")
    try:
        result = runner.export_qc_thumbnails(
            project_path=Path('/test/project.qpproj'),
            annotated=True,
            dry_run=True
        )
        print(f"   ✓ Command generated (returncode: {result.returncode})")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    print("\n✅ Dry-Run Execution: PASSED")
    return True


def test_error_handling():
    """Test error handling"""
    print("\n" + "=" * 60)
    print("Testing Error Handling")
    print("=" * 60)
    
    runner = QuPathRunner()
    
    # Test 1: Invalid script
    print("\n1. Testing invalid script name...")
    try:
        runner.run_script('nonexistent.groovy', dry_run=True)
        print("   ✗ Should have raised FileNotFoundError")
        return False
    except FileNotFoundError as e:
        print(f"   ✓ Correctly raised: {type(e).__name__}")
    
    # Test 2: Run without QuPath and without dry_run
    print("\n2. Testing execution without QuPath...")
    if runner.qupath_path is None:
        try:
            runner.run_script('00_create_project.groovy', dry_run=False)
            print("   ✗ Should have raised RuntimeError")
            return False
        except RuntimeError as e:
            print(f"   ✓ Correctly raised: {type(e).__name__}")
            print(f"   ✓ Message: {str(e)[:60]}...")
    else:
        print("   ⚠ Skipped (QuPath is installed)")
    
    print("\n✅ Error Handling: PASSED")
    return True


def test_backward_compatibility():
    """Test backward compatibility"""
    print("\n" + "=" * 60)
    print("Testing Backward Compatibility")
    print("=" * 60)
    
    print("\n1. Testing legacy function...")
    try:
        from c3pro_mil.pipeline.preprocessing.qupath_runner import run_qupath_script
        
        result = run_qupath_script(
            '00_create_project.groovy',
            args=['/test/dir'],
            dry_run=True
        )
        print(f"   ✓ run_qupath_script() works")
        print(f"   ✓ Return type: {type(result).__name__}")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    print("\n✅ Backward Compatibility: PASSED")
    return True


def main():
    """Run all tests"""
    print("\n" + "=" * 60)
    print("PHASE 4 QUPATH WRAPPER VALIDATION")
    print("=" * 60)
    
    results = {
        'initialization': False,
        'script_discovery': False,
        'dry_run_execution': False,
        'error_handling': False,
        'backward_compatibility': False
    }
    
    # Run tests
    try:
        results['initialization'] = test_initialization()
    except Exception as e:
        print(f"\n❌ Initialization FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        results['script_discovery'] = test_script_discovery()
    except Exception as e:
        print(f"\n❌ Script Discovery FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        results['dry_run_execution'] = test_dry_run_execution()
    except Exception as e:
        print(f"\n❌ Dry-Run Execution FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        results['error_handling'] = test_error_handling()
    except Exception as e:
        print(f"\n❌ Error Handling FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        results['backward_compatibility'] = test_backward_compatibility()
    except Exception as e:
        print(f"\n❌ Backward Compatibility FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    for name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{name:25s}: {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 ALL PHASE 4 TESTS PASSED")
        print("=" * 60)
        print("\nQuPathRunner is ready for use!")
        print("\nFeatures:")
        print("  ✓ Script execution wrapper")
        print("  ✓ Dry-run mode (no QuPath needed)")
        print("  ✓ High-level method interfaces")
        print("  ✓ Error handling")
        print("  ✓ Backward compatible")
        print("\nNext steps:")
        print("1. Update package exports")
        print("2. Commit Phase 4 changes")
        print("3. Proceed to Phase 5 (Feature extraction)")
        return 0
    else:
        print("⚠️  SOME TESTS FAILED")
        print("=" * 60)
        print("\nPlease fix failing tests before proceeding.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
