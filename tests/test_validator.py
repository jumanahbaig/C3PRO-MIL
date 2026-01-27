#!/usr/bin/env python3
"""
Quick test to verify the validation framework works
Creates identical and different test files and validates the validator
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
from PIL import Image
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from tests.validate_outputs import OutputValidator

def test_csv_validation():
    """Test CSV comparison"""
    print("Testing CSV validation...")
    
    # Create identical CSVs
    df = pd.DataFrame({
        'col1': [1, 2, 3],
        'col2': [4.5, 5.5, 6.5],
        'col3': ['a', 'b', 'c']
    })
    
    df.to_csv('test_outputs/test1.csv', index=False)
    df.to_csv('test_outputs/test2.csv', index=False)
    
    validator = OutputValidator(verbose=False)
    is_identical, msg = validator.compare_csv(
        Path('test_outputs/test1.csv'),
        Path('test_outputs/test2.csv')
    )
    
    assert is_identical, f"Identical CSVs should match: {msg}"
    print("  ✅ Identical CSV test passed")
    
    # Create different CSV
    df2 = df.copy()
    df2.loc[0, 'col1'] = 999
    df2.to_csv('test_outputs/test3.csv', index=False)
    
    is_identical, msg = validator.compare_csv(
        Path('test_outputs/test1.csv'),
        Path('test_outputs/test3.csv')
    )
    
    assert not is_identical, "Different CSVs should not match"
    print("  ✅ Different CSV test passed")

def test_npz_validation():
    """Test NPZ comparison"""
    print("Testing NPZ validation...")
    
    # Create identical NPZ files
    data = {
        'features': np.random.rand(100, 50),
        'labels': np.array([1, 2, 3, 4, 5])
    }
    
    np.savez('test_outputs/test1.npz', **data)
    np.savez('test_outputs/test2.npz', **data)
    
    validator = OutputValidator(verbose=False)
    is_identical, msg = validator.compare_npz(
        Path('test_outputs/test1.npz'),
        Path('test_outputs/test2.npz')
    )
    
    assert is_identical, f"Identical NPZ files should match: {msg}"
    print("  ✅ Identical NPZ test passed")
    
    # Create different NPZ
    data2 = data.copy()
    data2['features'] = np.random.rand(100, 50)
    np.savez('test_outputs/test3.npz', **data2)
    
    is_identical, msg = validator.compare_npz(
        Path('test_outputs/test1.npz'),
        Path('test_outputs/test3.npz')
    )
    
    assert not is_identical, "Different NPZ files should not match"
    print("  ✅ Different NPZ test passed")

def test_json_validation():
    """Test JSON comparison"""
    print("Testing JSON validation...")
    
    # Create identical JSON files
    data = {'key1': 'value1', 'key2': [1, 2, 3], 'key3': {'nested': True}}
    
    with open('test_outputs/test1.json', 'w') as f:
        json.dump(data, f)
    with open('test_outputs/test2.json', 'w') as f:
        json.dump(data, f)
    
    validator = OutputValidator(verbose=False)
    is_identical, msg = validator.compare_json(
        Path('test_outputs/test1.json'),
        Path('test_outputs/test2.json')
    )
    
    assert is_identical, f"Identical JSON files should match: {msg}"
    print("  ✅ Identical JSON test passed")

def test_image_validation():
    """Test image comparison"""
    print("Testing image validation...")
    
    # Create identical images
    img_array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    img = Image.fromarray(img_array)
    
    img.save('test_outputs/test1.png')
    img.save('test_outputs/test2.png')
    
    validator = OutputValidator(verbose=False)
    is_identical, msg = validator.compare_images(
        Path('test_outputs/test1.png'),
        Path('test_outputs/test2.png')
    )
    
    assert is_identical, f"Identical images should match: {msg}"
    print("  ✅ Identical image test passed")

def main():
    print("="*60)
    print("VALIDATION FRAMEWORK SELF-TEST")
    print("="*60)
    
    # Create test output directory
    Path('test_outputs').mkdir(exist_ok=True)
    
    try:
        test_csv_validation()
        test_npz_validation()
        test_json_validation()
        test_image_validation()
        
        print("\n" + "="*60)
        print("🎉 ALL VALIDATION TESTS PASSED")
        print("="*60)
        print("\nThe validation framework is working correctly!")
        print("Ready to use for refactoring validation.")
        
        return 0
        
    except AssertionError as e:
        print("\n" + "="*60)
        print("❌ VALIDATION TEST FAILED")
        print("="*60)
        print(f"Error: {e}")
        return 1
    except Exception as e:
        print("\n" + "="*60)
        print("❌ UNEXPECTED ERROR")
        print("="*60)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
