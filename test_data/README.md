# Test Data Directory

This directory is for storing small test datasets used during refactoring validation.

## Purpose
- Quick validation cycles (<5 min) instead of running full 8-hour pipelines
- Ensure refactored code produces identical outputs to original scripts
- Test edge cases and error handling

## Structure
```
test_data/
├── slides/           # Small test WSI files or sample images
├── tiles/            # Sample cell tiles for feature extraction testing
├── features/         # Pre-computed features for clustering tests
├── geojson/          # TRIDENT tissue masks for import testing
└── metadata/         # Clinical data and sample info
```

## Creating Test Data

### Option 1: Use Existing Small Slides
```bash
# Copy 2-3 small slides to test with
cp /path/to/small_slide_1.svs test_data/slides/
cp /path/to/small_slide_2.svs test_data/slides/
```

### Option 2: Extract Subset from Large Dataset
```bash
# Extract first 10k tiles from existing features
python -c "
import numpy as np
data = np.load('combined_features.npz', allow_pickle=True)
subset_features = data['features'][:10000]
subset_info = data['sample_info'][:10000]
np.savez('test_data/features/test_features.npz', 
         features=subset_features, 
         sample_info=subset_info)
"
```

### Option 3: Generate Synthetic Data
```bash
# Create synthetic tiles and features for pure logic testing
python tests/generate_synthetic_test_data.py
```

## Usage

After creating test data, run validation:

```bash
# Test feature extraction
python 03_uni2_feature_extraction.py --tile-dir test_data/tiles/ --output-dir test_outputs/features_original/

python -m c3pro_mil.pipeline.features.uni2_extractor --tile-dir test_data/tiles/ --output-dir test_outputs/features_refactored/

python tests/validate_outputs.py --npz test_outputs/features_original/features.npz test_outputs/features_refactored/features.npz
```

## Important Notes

⚠️ **Do not commit large files to git!**
- Add `test_data/slides/*.svs` to .gitignore
- Keep test data < 100MB total
- Document where to download larger test datasets if needed

✅ **Do commit:**
- Small synthetic test data
- Metadata/CSV files
- Scripts to generate test data
