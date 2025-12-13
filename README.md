# Ava Telecom Customer Churn Prediction

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A professional-grade machine learning solution for predicting customer churn at Ava Telecom. This project provides a production-ready pipeline for feature engineering, model training, and customer churn prediction using state-of-the-art algorithms.

## 🎯 Features

- **Robust Data Loading**: Flexible file discovery with comprehensive error handling
- **Advanced Feature Engineering**:
  - Text feature extraction with TF-IDF and SVD dimensionality reduction
  - Categorical variable encoding with LabelEncoder
  - Numerical value imputation with median strategy
  - Automatic feature alignment between train/test sets
- **Multiple Model Support**:
  - LightGBM classifier (primary)
  - RandomForest fallback for compatibility
- **Cross-Validation**: Stratified K-fold cross-validation for robust evaluation
- **Production Ready**:
  - Modular, well-documented code
  - Comprehensive logging
  - Command-line interface
  - Model persistence with joblib
  - Professional packaging and distribution

## 📋 Requirements

- Python 3.8 or higher
- See `requirements.txt` for dependencies

## 🚀 Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/aiMahdiX/ava-telecom-churn.git
cd ava-telecom-churn
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Usage

#### Command Line

Basic usage:
```bash
python main.py --data-dir data
```

Advanced options:
```bash
python main.py \
  --data-dir data \
  --train-file train.csv \
  --test-file test.csv \
  --output-dir results \
  --cv-folds 10
```

#### Python API

```python
from src.data_loader import load_datasets
from src.feature_engineering import FeatureEngineer
from src.model_training import ModelTrainer
from src.prediction import PredictionEngine

# Load data
train_df, test_df = load_datasets("data")

# Engineer features
engineer = FeatureEngineer()
X_train, y_train, X_test, train_ids, test_ids, metadata = engineer.build_features(
    train_df, test_df
)

# Train models
trainer = ModelTrainer(n_splits=5)
test_preds, models = trainer.train(X_train, y_train, X_test)

# Generate predictions
engine = PredictionEngine(models, metadata)
submission = engine.create_submission(test_preds, test_ids, "submission.csv")
```

## 📁 Project Structure

```
ava-telecom-churn/
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Data loading module
│   ├── feature_engineering.py  # Feature processing
│   ├── model_training.py       # Model training pipeline
│   └── prediction.py           # Prediction generation
├── tests/
│   ├── __init__.py
│   ├── test_data_loader.py
│   ├── test_feature_engineering.py
│   └── test_model_training.py
├── configs/
│   └── config.yaml             # Configuration file
├── data/
│   ├── train.csv               # Training data
│   └── test.csv                # Test data
├── main.py                     # Application entry point
├── requirements.txt            # Python dependencies
├── setup.cfg                   # Setup configuration
├── pyproject.toml              # Project metadata
├── .gitignore                  # Git ignore rules
├── README.md                   # This file
├── CONTRIBUTING.md             # Contribution guidelines
└── LICENSE                     # MIT License
```

## 📊 Data Format

### Expected Input

The project expects CSV files with the following structure:

**train.csv**:
- `custId` (or similar): Customer identifier
- `custExit` (or similar): Binary target variable (0/1)
- Other features: numerical, categorical, or text

**test.csv**:
- `custId`: Customer identifier
- Feature columns: Same as training set

### Output

**submission.csv**:
```csv
custId,custExit
1,0.234
2,0.876
...
```

## 🔧 Configuration

Key parameters can be adjusted in `main.py`:

```python
FeatureEngineer(
    text_max_features=5000,      # TF-IDF features
    svd_components=50,           # SVD reduction
    text_ngram_range=(1, 2)      # N-gram range
)

ModelTrainer(
    n_splits=5,                  # CV folds
    use_lightgbm=True,           # Model choice
    random_state=42              # Reproducibility
)
```

## 📈 Model Performance

The pipeline achieves competitive results through:
- Advanced feature engineering
- Ensemble methods with cross-validation
- LightGBM optimization
- ROC-AUC metric optimization

Cross-validation results are logged during training.

## 🧪 Testing

Run unit tests:
```bash
pytest tests/ -v
```

With coverage:
```bash
pytest tests/ --cov=src --cov-report=html
```

## 📝 Logging

The application provides comprehensive logging output:

```
INFO - Starting feature engineering pipeline
INFO - Processing text column: description
INFO - SVD reduced to 50 components
INFO - Training fold 1/5
INFO - OOF ROC AUC Score: 0.85234
```

Control logging level in `main.py`:
```python
logging.basicConfig(level=logging.DEBUG)  # For detailed output
```

## 🤝 Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## 👤 Authors

- Your Organization
- Contributors welcome!

## 🔗 Related Links

- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Pandas Documentation](https://pandas.pydata.org/)

## ⚠️ Disclaimer

This solution is provided as-is. Performance depends on data quality and feature relevance. Always validate results with domain experts.

## 📧 Contact

For questions or support, please open an issue on GitHub or contact aimahdix120@outlook.com.

---

**Last Updated**: December 2025
