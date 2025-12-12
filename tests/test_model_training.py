"""
Unit tests for model_training module
"""

import pytest
import numpy as np
from src.model_training import ModelTrainer


@pytest.fixture
def sample_training_data():
    """Create sample training data."""
    np.random.seed(42)
    n_samples = 100
    n_features = 20

    X_train = np.random.randn(n_samples, n_features)
    y_train = np.random.randint(0, 2, n_samples)

    X_test = np.random.randn(50, n_features)

    return X_train, y_train, X_test


class TestModelTrainer:
    """Test cases for ModelTrainer class."""

    def test_init(self):
        """Test ModelTrainer initialization."""
        trainer = ModelTrainer(n_splits=5, random_state=42)

        assert trainer.n_splits == 5
        assert trainer.random_state == 42
        assert len(trainer.models) == 0

    def test_train_with_valid_data(self, sample_training_data):
        """Test model training with valid data."""
        X_train, y_train, X_test = sample_training_data

        trainer = ModelTrainer(n_splits=3, use_lightgbm=False)
        test_preds, models = trainer.train(X_train, y_train, X_test)

        # Check results
        assert len(models) == 3
        assert test_preds is not None
        assert test_preds.shape[0] == X_test.shape[0]
        assert trainer.oof_predictions is not None
        assert trainer.oof_predictions.shape[0] == X_train.shape[0]

    def test_train_without_test_data(self, sample_training_data):
        """Test training without test data."""
        X_train, y_train, _ = sample_training_data

        trainer = ModelTrainer(n_splits=3, use_lightgbm=False)
        test_preds, models = trainer.train(X_train, y_train, X_test=None)

        assert test_preds is None
        assert len(models) == 3

    def test_train_requires_y_train(self, sample_training_data):
        """Test that training requires y_train."""
        X_train, _, X_test = sample_training_data

        trainer = ModelTrainer(n_splits=3)

        with pytest.raises(ValueError):
            trainer.train(X_train, y_train=None, X_test=X_test)

    def test_evaluate(self, sample_training_data):
        """Test model evaluation."""
        X_train, y_train, X_test = sample_training_data

        trainer = ModelTrainer(n_splits=3, use_lightgbm=False)
        trainer.train(X_train, y_train, X_test)

        metrics = trainer.evaluate(y_train)

        assert "roc_auc" in metrics
        assert 0 <= metrics["roc_auc"] <= 1

    def test_feature_importance(self, sample_training_data):
        """Test feature importance extraction."""
        X_train, y_train, X_test = sample_training_data

        trainer = ModelTrainer(n_splits=2, use_lightgbm=False)
        trainer.train(X_train, y_train, X_test)

        importances = trainer.get_feature_importance()

        assert isinstance(importances, dict)
        assert len(importances) > 0

    def test_predictions_in_valid_range(self, sample_training_data):
        """Test that predictions are in valid probability range."""
        X_train, y_train, X_test = sample_training_data

        trainer = ModelTrainer(n_splits=3, use_lightgbm=False)
        test_preds, _ = trainer.train(X_train, y_train, X_test)

        # Check that predictions are in [0, 1]
        assert np.all(test_preds >= 0)
        assert np.all(test_preds <= 1)


class TestModelTrainerEdgeCases:
    """Test edge cases and error handling."""

    def test_imbalanced_classes(self):
        """Test handling of imbalanced classes."""
        X_train = np.random.randn(100, 20)
        y_train = np.array([0] * 95 + [1] * 5)  # Highly imbalanced
        X_test = np.random.randn(20, 20)

        trainer = ModelTrainer(n_splits=3, use_lightgbm=False)
        test_preds, models = trainer.train(X_train, y_train, X_test)

        assert len(models) == 3
        assert test_preds.shape[0] == X_test.shape[0]

    def test_single_feature(self):
        """Test training with single feature."""
        X_train = np.random.randn(100, 1)
        y_train = np.random.randint(0, 2, 100)
        X_test = np.random.randn(20, 1)

        trainer = ModelTrainer(n_splits=2, use_lightgbm=False)
        test_preds, models = trainer.train(X_train, y_train, X_test)

        assert len(models) == 2

    def test_large_n_splits(self):
        """Test with large number of CV folds."""
        X_train = np.random.randn(50, 10)
        y_train = np.random.randint(0, 2, 50)
        X_test = np.random.randn(10, 10)

        trainer = ModelTrainer(n_splits=10, use_lightgbm=False)
        test_preds, models = trainer.train(X_train, y_train, X_test)

        assert len(models) == 10
