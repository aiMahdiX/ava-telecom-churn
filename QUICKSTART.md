# Ava Telecom Churn Prediction - Quick Reference

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the pipeline
python main.py --data-dir data --output-dir output

# 3. Check results
cat output/submission.csv
```

## File Structure

```
ava-telecom-churn/
├── src/                    # Main package
│   ├── data_loader.py     # Data loading
│   ├── feature_engineering.py  # Feature processing
│   ├── model_training.py  # Model training
│   └── prediction.py      # Predictions
├── tests/                  # Unit tests
├── configs/                # Configuration files
├── data/                   # Data directory (train.csv, test.csv)
├── output/                 # Results directory
├── main.py                 # Main entry point
└── requirements.txt        # Dependencies
```

## Key Commands

### Running the Pipeline

```bash
# Basic run
python main.py

# With custom data directory
python main.py --data-dir my_data --output-dir results

# With more CV folds
python main.py --cv-folds 10
```

### Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src

# Run specific test
pytest tests/test_data_loader.py -v
```

### Code Quality

```bash
# Format code
black src/ tests/

# Check style
flake8 src/

# Sort imports
isort src/
```

### Docker

```bash
# Build image
docker build -t ava-telecom .

# Run container
docker run -v $(pwd)/data:/app/data -v $(pwd)/output:/app/output ava-telecom
```

## Configuration

Edit `configs/config.yaml` to customize:
- Model parameters
- Feature engineering settings
- Cross-validation splits
- Output format

## Module Overview

### data_loader.py
- `DataLoader`: Load and validate datasets
- `load_datasets()`: Convenience function

### feature_engineering.py
- `FeatureEngineer`: Complete feature pipeline
  - Text vectorization (TF-IDF + SVD)
  - Categorical encoding
  - Numerical imputation

### model_training.py
- `ModelTrainer`: Cross-validation training
  - LightGBM or RandomForest
  - Stratified K-fold CV
  - Automatic early stopping

### prediction.py
- `PredictionEngine`: Prediction generation
  - Ensemble predictions
- `save_model()`: Persist models
- `load_model()`: Load saved models

## Common Issues

| Issue | Solution |
|-------|----------|
| LightGBM import error | `pip install lightgbm --no-binary lightgbm` |
| File not found | Check data/ directory has train.csv, test.csv |
| Out of memory | Reduce text_max_features or SVD components |
| Tests fail | Run `pip install pytest pytest-cov` |

## Performance Tips

- Increase `n_splits` for better validation
- Adjust `text_max_features` for text-heavy data
- Use `--cv-folds` parameter for faster testing
- Enable parallel processing with `n_jobs=-1`

## Support

- Documentation: [README.md](README.md)
- Issues: GitHub Issues
- Contributing: [CONTRIBUTING.md](CONTRIBUTING.md)
