# Urban2Vec - Street View Image Embedding (Step 1)

This directory contains the standalone implementation of Urban2Vec's **street view image embedding** (Step 1). You can use this to train visual embeddings from street view images with GPS coordinates, without needing POI data or demographic analysis.

## Quick Start

### 1. Data Preparation

Prepare your street view images and metadata in the following structure:

```
meta_data/image_meta/
├── 0/                    # Subdirectory 0
│   ├── 10001.png
│   ├── 10002.png
│   └── ...
├── 1/                    # Subdirectory 1
│   ├── 20001.png
│   └── ...
├── ...
├── 0.csv                 # Metadata for subdirectory 0
├── 1.csv                 # Metadata for subdirectory 1
└── ...
```

**CSV Format Requirements:**
- Must have a header row (will be skipped)
- Columns must be in exact order (index-based, not name-based):
  - Column 0: Image filename (without extension)
  - Column 2: Census tract FIPS code (integer)
  - Column 5: Latitude (float)
  - Column 6: Longitude (float)

**Example CSV content:**
```csv
filename,fips,lat,lon,...
10001,06001400100,37.7749,-122.4194,...
10002,06001400200,37.7750,-122.4195,...
```

### 2. Preprocessing (Generate Training Pairs)

Run the preprocessing scripts to create training/validation pairs:

```bash
# 1. Create spatial context (k-nearest neighbors)
cd pic_preprocess
python pic_form_context.py

# 2. Generate training pairs
python pic_form_pair.py
```

**Output files:**
- `context_knn.pickle`: Dictionary of image paths to their nearest neighbors
- `data_knn.pickle`: List of all images with metadata
- `train_pair_knn.pickle`: 100,000 training pairs
- `val_pair_knn.pickle`: 20,000 validation pairs

**Note:** You may need to modify paths in these scripts to match your directory structure.

### 3. Training

Configure `train_place_embedding.py` with your paths:

```python
# Update these paths in train_place_embedding.py
data_dir = '/path/to/your/street_view/images'
train_path_list_path = '../pic_preprocess/train_pair_knn.pickle'
val_path_list_path = '../pic_preprocess/val_pair_knn.pickle'
CNN_model_path = '/path/to/pretrained/inception_v3_google-1a9a5a14.pth'
ckpt_save_dir = 'checkpoint/your_experiment'
```

**Key parameters:**
- `embedding_dim`: Embedding dimension (default: 50, recommended: 200)
- `batch_size`: Batch size (default: 72)
- `num_epochs`: Training epochs (default: 21)
- `margin`: Margin for triplet loss (default: 5)

Run training:
```bash
python train_place_embedding.py
```

### 4. Extract Embeddings

Use the provided script to extract embeddings for new images:

```bash
# Single image
python extract_embedding.py --model checkpoint/your_model.tar --image path/to/image.png --output embedding.npy

# Directory of images
python extract_embedding.py --model checkpoint/your_model.tar --dir path/to/images/ --output embeddings.pickle

# List of image paths
python extract_embedding.py --model checkpoint/your_model.tar --list image_list.txt --output embeddings.npy
```

## Detailed Pipeline

### A. Data Requirements

1. **Images**: PNG format, RGB mode
2. **Metadata**: CSV files with GPS coordinates and location IDs
3. **Directory structure**: 1200 subdirectories (0-1199) with corresponding CSV files

### B. Preprocessing Steps

The preprocessing creates training pairs based on **geographical proximity**:

1. **Spatial Context (`pic_form_context.py`)**:
   - For each image, find 6 nearest neighbors using great-circle distance
   - Creates `context_knn.pickle` mapping each image to its neighbors

2. **Pair Generation (`pic_form_pair.py`)**:
   - Creates anchor-positive pairs from spatial context
   - Randomly splits data into train/val sets
   - Samples 100,000 training pairs and 20,000 validation pairs

### C. Training Details

**Model Architecture:**
- Modified Inception3 (output: 2048-dim features)
- Linear layer to embedding dimension (default: 50 or 200)

**Loss Function:**
- Triplet loss with margin ranking
- Positive pairs: geographically close images
- Negative pairs: random images (in-batch negative sampling)

**Training Process:**
- Uses MarginRankingLoss with margin=5
- Distance metric: Euclidean distance (L2)
- Optimizer: Adam with amsgrad
- Learning rate scheduling: StepLR

### D. Embedding Extraction

The `extract_embedding.py` script supports:
- Single images or batches
- Multiple output formats (npy, npz, pickle)
- GPU acceleration if available

**Model Types:**
- `PlaceImageEmb`: Same as training model
- `PlaceImageSkipGram`: Alternative architecture

## File Structure

```
urban2vec_step1/
├── train_place_embedding.py     # Main training script
├── extract_embedding.py         # Embedding extraction script
├── embedding.py                 # Original embedding script (for reference)
├── mymodels/
│   └── skip_gram.py            # Model definitions
├── utils/
│   └── image_dataset.py        # Dataset classes
├── README_STREETVIEW.md        # This file
└── __init__.py
```

## Configuration Tips

### For Custom Datasets

1. **Adjust subdirectory count**: Modify `range(1200)` in `pic_form_context.py` to match your dataset
2. **Update CSV parsing**: If your CSV has different columns, update indices in `pic_form_context.py` and `pic_form_pair.py`
3. **Modify pair counts**: Change `train_pair` and `val_pair` sampling in `pic_form_pair.py`

### Training Parameters

Key parameters in `train_place_embedding.py`:
```python
embedding_dim = 200      # Recommended for better representation
batch_size = 64          # Adjust based on GPU memory
margin = [5]             # Triplet loss margin
learning_rate = [0.0005] # Learning rate
num_epochs = 21          # Training epochs
```

### Pre-trained Weights

The training script expects a pre-trained Inception v3 model. Download from:
- [Inception v3 Google weights](https://download.pytorch.org/models/inception_v3_google-1a9a5a14.pth)
- Or use torchvision's pretrained model: `models.inception_v3(pretrained=True)`

## Troubleshooting

### Common Issues

1. **File not found errors**:
   - Check all path variables in scripts
   - Ensure CSV files exist in `meta_data/image_meta/`
   - Verify image paths match CSV entries

2. **Memory issues**:
   - Reduce `batch_size` in training
   - Use smaller `embedding_dim`
   - Enable gradient checkpointing if needed

3. **Training instability**:
   - Try smaller learning rate
   - Adjust margin parameter
   - Increase batch size for better negative sampling

### Performance Optimization

- Use GPU if available (automatically detected)
- Adjust `num_workers` in DataLoader for faster I/O
- Use mixed precision training for faster training on modern GPUs

## References

- Original paper: [Urban2Vec: Incorporating Street View Imagery and POIs for Multi-Modal Urban Neighborhood Embedding](https://ojs.aaai.org/index.php/AAAI/article/view/5450)
- Code repository: [Urban2Vec GitHub](https://github.com/urban2vec/urban2vec)

## Citation

If you use this code, please cite the original paper:
```bibtex
@inproceedings{wang2020urban2vec,
  title={Urban2vec: Incorporating street view imagery and pois for multi-modal urban neighborhood embedding},
  author={Wang, Zhecheng and Li, Haoyuan and Rajagopal, Ram},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={34},
  number={01},
  pages={1013--1020},
  year={2020}
}
```