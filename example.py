"""
Example usage of Ava Telecom Churn Prediction module

This script demonstrates how to use the package programmatically.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.data_loader import load_datasets
from src.feature_engineering import FeatureEngineer
from src.model_training import ModelTrainer
from src.prediction import PredictionEngine


def example_basic_usage():
    """Basic example of the complete pipeline."""
    print("=" * 60)
    print("Example 1: Basic Pipeline Usage")
    print("=" * 60)

    # Load data
    print("\n1. Loading data...")
    train_df, test_df = load_datasets("data")
    print(f"   Train shape: {train_df.shape}")
    print(f"   Test shape: {test_df.shape}")

    # Feature engineering
    print("\n2. Feature engineering...")
    engineer = FeatureEngineer()
    X_train, y_train, X_test, train_ids, test_ids, metadata = engineer.build_features(
        train_df, test_df
    )
    print(f"   X_train shape: {X_train.shape}")
    print(f"   X_test shape: {X_test.shape}")

    # Model training
    print("\n3. Training models...")
    trainer = ModelTrainer(n_splits=5)
    test_preds, models = trainer.train(X_train, y_train, X_test)
    print(f"   Models trained: {len(models)}")
    print(f"   Test predictions shape: {test_preds.shape}")

    # Generate predictions
    print("\n4. Generating predictions...")
    engine = PredictionEngine(models, metadata)
    submission = engine.create_submission(test_preds, test_ids, "submission.csv")
    print(f"   Submission created: {len(submission)} rows")
    print(f"\n   Sample predictions:")
    print(submission.head())


def example_custom_parameters():
    """Example with custom parameters."""
    print("\n\n" + "=" * 60)
    print("Example 2: Custom Parameters")
    print("=" * 60)

    train_df, test_df = load_datasets("data")

    # Custom feature engineering
    print("\n1. Feature engineering with custom parameters...")
    engineer = FeatureEngineer(
        text_max_features=3000,
        svd_components=30,
        text_ngram_range=(1, 3)
    )
    X_train, y_train, X_test, train_ids, test_ids, metadata = engineer.build_features(
        train_df, test_df
    )
    print(f"   Features: {X_train.shape[1]}")

    # Custom model training
    print("\n2. Model training with custom parameters...")
    trainer = ModelTrainer(
        n_splits=10,
        use_lightgbm=True,
        random_state=123
    )
    test_preds, models = trainer.train(X_train, y_train, X_test)
    metrics = trainer.evaluate(y_train)
    print(f"   ROC AUC: {metrics['roc_auc']:.4f}")


def example_model_persistence():
    """Example of saving and loading models."""
    print("\n\n" + "=" * 60)
    print("Example 3: Model Persistence")
    print("=" * 60)

    train_df, test_df = load_datasets("data")

    # Train models
    print("\n1. Training models...")
    engineer = FeatureEngineer()
    X_train, y_train, X_test, _, test_ids, metadata = engineer.build_features(
        train_df, test_df
    )

    trainer = ModelTrainer(n_splits=3)
    test_preds, models = trainer.train(X_train, y_train, X_test)

    # Save models
    print("\n2. Saving models...")
    engine = PredictionEngine(models, metadata)
    engine.save_model(models, metadata, "saved_model.pkl")
    print("   Models saved to saved_model.pkl")

    # Load models
    print("\n3. Loading models...")
    loaded_models, loaded_metadata = engine.load_model("saved_model.pkl")
    print(f"   Loaded {len(loaded_models)} models")

    # Use loaded models
    print("\n4. Making predictions with loaded models...")
    loaded_engine = PredictionEngine(loaded_models, loaded_metadata)
    predictions = loaded_engine.predict(X_test)
    print(f"   Predictions: {predictions.shape}")


if __name__ == "__main__":
    print("\nAva Telecom Churn Prediction - Usage Examples\n")

    try:
        # Run examples (comment out if data not available)
        example_basic_usage()
        # example_custom_parameters()
        # example_model_persistence()

    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nPlease ensure you have train.csv and test.csv in the data/ directory")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise
