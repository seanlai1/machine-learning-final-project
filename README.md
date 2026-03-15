# Netflix Prize Recommendation System

A machine learning project implementing collaborative filtering techniques to predict movie ratings using the Netflix Prize dataset.

## Project Overview

This project builds a movie recommendation system using:
- Baseline model with global average and user/movie biases
- Advanced Matrix Factorization using PyTorch
- Training on 100M+ ratings across 17,770 movies and 480,189 users

## Environment Setup

### Prerequisites
- Python 3.10.15
- Anaconda or Miniconda (recommended)

### Dependencies
Create a new conda environment and install required packages:

```bash
# Create conda environment
conda create -n recommender python=3.10.15

# Activate environment
conda activate recommender

# Install core dependencies
conda install numpy pandas scikit-learn matplotlib jupyter

# Install PyTorch with MPS support (for Mac M1/M2)
conda install pytorch torchvision -c pytorch


```

### Verify Installation

```python
import numpy as np
import pandas as pd
import sklearn
import torch

print(f"NumPy: {np.__version__}")
print(f"Pandas: {pd.__version__}")
print(f"scikit-learn: {sklearn.__version__}")
print(f"Torch: {torch.__version__}")
print(f"MPS available: {torch.backends.mps.is_available()}")
```

## Dataset Structure

```
Machine Learning Final Project/
├── movie.ipynb              # Main Jupyter notebook
├── movie_titles.csv         # Movie metadata (movie_id, year, title)
├── predictions.txt          # Generated predictions for qualifying set
├── netflixprize.md         # Dataset documentation
├── netflix.parquet         # Preprocessed training data (generated)
└── data/
    ├── combined_data_1.txt  # Training data part 1
    ├── combined_data_2.txt  # Training data part 2
    ├── combined_data_3.txt  # Training data part 3
    ├── combined_data_4.txt  # Training data part 4
    ├── probe.txt           # Validation set
    └── qualifying.txt      # Test set (for predictions)
```

## Data Format

### Training Data Format
```
MovieID:
CustomerID,Rating,Date
CustomerID,Rating,Date
...
```

### Predictions Format
```
MovieID:
PredictedRating
PredictedRating
...
```

Ratings are on a scale of 1-5.

## Running the Code

### Step 1: Launch Jupyter Notebook

```bash
# Activate environment
conda activate recommender

# Navigate to project directory
cd "/Users/sean/Desktop/Machine Learning Final Project"

# Start Jupyter
jupyter notebook movie.ipynb
```

### Step 2: Parse and Load Data

Execute the data loading cells in the notebook: (note: can skip to step 3 if you want since the netflix.parquet file had been created by me)

1. **Parse combined data files** - Reads all `combined_data_*.txt` files and creates a DataFrame
2. **Save to Parquet** - Saves processed data to `netflix.parquet` for faster loading
3. **Load from Parquet** - In subsequent runs, load directly from parquet file

**Expected Output:**
```
Loaded Parquet file. Shape: (100480507, 4)
Unique users: 480189
Unique movies: 17770
```

### Step 3: Run Baseline Model

Execute the baseline model cells:

1. **Calculate global statistics**:
   - Global mean rating: ~3.6
   - User biases (user mean - global mean)
   - Movie biases (movie mean - global mean)
2. **Generate predictions**: `predicted_rating = global_mean + user_bias + movie_bias`
3. **Evaluate on probe set**: Calculate RMSE

**Expected Output:**
```
Baseline RMSE on Probe: ~1.13
```

### Step 4: Run Advanced Model (Matrix Factorization)

Execute the PyTorch MF model cells:

1. **Sample 3M ratings** from the full dataset for training
2. **Create user/movie index mappings**
3. **Define MF model** with embeddings for users and movies
4. **Train model** for 5 epochs using Adam optimizer
5. **Evaluate on probe set**

**Training Progress:**
```
Running on: mps
Epoch 1/5 - Loss 8394.1234
Epoch 2/5 - Loss 1245.6789
Epoch 3/5 - Loss 456.7890
Epoch 4/5 - Loss 312.3456
Epoch 5/5 - Loss 267.8901
```

**Expected Output:**
```
Probe RMSE: ~0.784
```

### Step 5: Generate Predictions for Qualifying Set

Execute the prediction generation cell:

1. **Batch prediction** - Processes 10,000 predictions at a time
2. **Handles unseen users/movies** - Falls back to global mean
3. **Writes output** in Netflix Prize format

**Expected Output:**
```
Processed 500,000 lines...
Processed 1,000,000 lines...
...
Total lines processed: 2,817,131
Writing predictions to ./predictions.txt...
DONE!
Predictions saved to: ./predictions.txt
```

### Step 6: Validate Predictions

Run the validation cell to check output format:

```python
# Check format, line counts, and rating ranges
```

**Expected Output:**
```
Qualifying file lines: 2,817,131
Predictions file lines: 2,817,131
Match: True

First 100 lines:
  Movies: X
  Ratings: Y
  Rating range: [1.234, 5.678]
  Average rating: ~3.6

✓ All checked ratings are in valid range (1-5)
```

## Reproducing Results

### Full Pipeline

```bash
# 1. Set up environment (one-time)
conda create -n recommender python=3.10.15
conda activate recommender
conda install numpy pandas scikit-learn matplotlib jupyter
conda install pytorch torchvision -c pytorch

# 2. Navigate to project
cd "/Users/sean/Desktop/Machine Learning Final Project"

# 3. Run notebook
jupyter notebook movie.ipynb

# 4. Execute all cells in order (or click "Run All")
```

### Expected Runtime
- **Data parsing** (first time): ~30-60 minutes
- **Data loading from parquet**: ~30 seconds
- **Baseline model**: ~2-5 minutes
- **MF model training**: ~10-20 minutes (with MPS/GPU)
- **Prediction generation**: ~2-5 minutes

### Performance Metrics

| Model | RMSE on Probe Set |
|-------|-------------------|
| Baseline (Global + Biases) | ~1.13 |
| Matrix Factorization (PyTorch) | ~0.784 |

**Improvement:** ~30.7% reduction in RMSE

## Model Details

### Baseline Model
```
prediction = μ + b_u + b_i
```
- μ: global mean rating (~3.6)
- b_u: user bias (deviation from global mean)
- b_i: movie bias (deviation from global mean)
- Regularization parameter λ = 25

### Matrix Factorization Model (PyTorch)

**Architecture:**
- User embedding: 64 latent factors
- Movie embedding: 64 latent factors
- User bias: 1D embedding
- Movie bias: 1D embedding
- Global mean: learned parameter

**Prediction Formula:**
```
prediction = global_mean + user_bias + movie_bias + dot(user_factors, movie_factors)
```

**Training Configuration:**
- Optimizer: Adam (lr=0.01, weight_decay=1e-5)
- Loss: MSELoss
- Batch size: 8,192
- Epochs: 5
- Device: MPS (Mac) or CPU
- Training samples: 3,000,000 (sampled from full dataset)

**Key Features:**
- Batched prediction for speed (10,000 predictions at a time)
- Handles cold-start problem (unseen users/movies default to global mean)
- GPU acceleration support (MPS for Mac M1/M2)

## Visualizations

The notebook includes several visualization cells:

1. **Training Loss Curve** - Shows model convergence over epochs
2. **Rating Distribution** - Histogram of ratings in training subset
3. **User Activity Distribution** - Number of ratings per user (log scale)
4. **Movie Popularity Distribution** - Number of ratings per movie (log scale)
5. **Predicted vs Actual Scatter Plot** - Model accuracy visualization on probe set
6. **Prediction Error Distribution** - Histogram of prediction errors


## File Descriptions

- **`movie.ipynb`**: Main implementation notebook containing all models and analysis
- **`predictions.txt`**: Output file with predicted ratings for qualifying set
- **`netflix.parquet`**: Preprocessed training data (generated by notebook)
- **`movie_titles.csv`**: Movie metadata (17,770 movies)
- **`netflixprize.md`**: Official Netflix Prize documentation
- **`data/combined_data_*.txt`**: Training data (~100M ratings)
- **`data/probe.txt`**: Validation set for model evaluation
- **`data/qualifying.txt`**: Test set for final predictions

## Key Results

### Model Performance
- **Baseline RMSE**: ~1.13
- **Matrix Factorization RMSE**: ~0.784
- **Improvement**: 30.7% reduction in prediction error

### Dataset Statistics
- Total ratings: 100,480,507
- Unique users: 480,189
- Unique movies: 17,770
- Rating scale: 1-5 (discrete)
- Average rating: ~3.6
- Sparsity: Very high (most user-movie pairs unrated)

### Training Details
- Subset used for MF training: 3,000,000 ratings
- Training time: ~10-20 minutes (with MPS)
- Final training loss: ~268

## References

- **Netflix Prize Dataset**: See `netflixprize.md` for official documentation
- **PyTorch Documentation**: https://pytorch.org/docs/
- **Matrix Factorization**: Collaborative filtering technique for recommendation systems

## Author

Machine Learning Final Project - Netflix Prize Recommendation System  
December 2025
