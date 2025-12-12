"""
Unit tests for feature_engineering module
"""

import pytest
import pandas as pd
import numpy as np
from src.feature_engineering import FeatureEngineer


@pytest.fixture
def sample_data():
    """Create sample training and test data."""
    train_df = pd.DataFrame({
        "custId": [1, 2, 3, 4, 5],
        "numerical_feature": [1.0, 2.0, np.nan, 4.0, 5.0],
        "categorical_feature": ["A", "B", "A", np.nan, "C"],
        "text_feature": [
            "good customer service",
            "poor network quality",
            "excellent support team",
            "bad experience",
            "great product"
        ],
        "target": [0, 1, 0, 1, 0]
    })

    test_df = pd.DataFrame({
        "custId": [6, 7, 8],
        "numerical_feature": [3.0, np.nan, 5.5],
        "categorical_feature": ["B", "A", "D"],
        "text_feature": [
            "good service",
            "bad quality",
            "excellent team"
        ]
    })

    return train_df, test_df


class TestFeatureEngineer:
    """Test cases for FeatureEngineer class."""

    def test_init(self):
        """Test FeatureEngineer initialization."""
        engineer = FeatureEngineer(
            text_max_features=3000,
            svd_components=30,
            text_ngram_range=(1, 3)
        )

        assert engineer.text_max_features == 3000
        assert engineer.svd_components == 30
        assert engineer.text_ngram_range == (1, 3)

    def test_build_features(self, sample_data):
        """Test complete feature engineering pipeline."""
        train_df, test_df = sample_data
        engineer = FeatureEngineer()

        X_train, y_train, X_test, train_ids, test_ids, metadata = engineer.build_features(
            train_df, test_df
        )

        # Check shapes
        assert X_train.shape[0] == 5  # 5 samples
        assert X_test.shape[0] == 3   # 3 samples
        assert X_train.shape[1] == X_test.shape[1]  # Same features

        # Check outputs
        assert y_train is not None
        assert len(y_train) == 5
        assert np.array_equal(train_ids, [1, 2, 3, 4, 5])
        assert np.array_equal(test_ids, [6, 7, 8])

        # Check metadata
        assert "vectorizer" in metadata
        assert "label_encoders" in metadata
        assert "feature_columns" in metadata

    def test_extract_ids(self, sample_data):
        """Test ID extraction."""
        train_df, test_df = sample_data
        engineer = FeatureEngineer()

        id_col, tr_ids, te_ids = engineer._extract_ids(train_df, test_df)

        assert id_col == "custId"
        assert np.array_equal(tr_ids, [1, 2, 3, 4, 5])
        assert np.array_equal(te_ids, [6, 7, 8])

    def test_extract_target(self, sample_data):
        """Test target extraction."""
        train_df, test_df = sample_data
        engineer = FeatureEngineer()

        target_col, y = engineer._extract_target(train_df)

        assert target_col == "target"
        assert np.array_equal(y, [0, 1, 0, 1, 0])

    def test_impute_numerical(self, sample_data):
        """Test numerical imputation."""
        train_df, test_df = sample_data
        engineer = FeatureEngineer()

        # Check NaN before imputation
        assert train_df["numerical_feature"].isna().sum() > 0

        train_df_imputed, test_df_imputed = engineer._impute_numerical(
            train_df.copy(), test_df.copy()
        )

        # Check NaN after imputation
        assert train_df_imputed["numerical_feature"].isna().sum() == 0
        assert test_df_imputed["numerical_feature"].isna().sum() == 0

    def test_encode_categorical(self, sample_data):
        """Test categorical encoding."""
        train_df, test_df = sample_data
        engineer = FeatureEngineer()

        train_df_encoded, test_df_encoded = engineer._encode_categorical(
            train_df.copy(), test_df.copy()
        )

        # Check that values are numeric
        assert train_df_encoded["categorical_feature"].dtype in [np.int32, np.int64, int]

        # Check label encoders were created
        assert "categorical_feature" in engineer.label_encoders

    def test_text_feature_processing(self, sample_data):
        """Test text feature processing."""
        train_df, test_df = sample_data
        engineer = FeatureEngineer(svd_components=2)

        # Add text components to train data
        X_train_before = train_df.shape[1]

        train_df_processed, test_df_processed = engineer._process_text_features(
            train_df.copy(), test_df.copy()
        )

        # Check that text column was removed and SVD components were added
        assert "text_feature" not in train_df_processed.columns
        assert any("text_comp" in col for col in train_df_processed.columns)

        # Check SVD components count
        text_comp_cols = [col for col in train_df_processed.columns if "text_comp" in col]
        assert len(text_comp_cols) == 2


class TestFeatureEngineerEdgeCases:
    """Test edge cases and error handling."""

    def test_no_text_column(self):
        """Test feature engineering without text column."""
        train_df = pd.DataFrame({
            "custId": [1, 2, 3],
            "feature1": [1.0, 2.0, 3.0],
            "target": [0, 1, 0]
        })

        test_df = pd.DataFrame({
            "custId": [4, 5],
            "feature1": [4.0, 5.0]
        })

        engineer = FeatureEngineer()
        X_train, y_train, X_test, _, _, _ = engineer.build_features(train_df, test_df)

        assert X_train.shape[0] == 3
        assert X_test.shape[0] == 2

    def test_all_missing_values(self):
        """Test handling of columns with all missing values."""
        train_df = pd.DataFrame({
            "custId": [1, 2, 3],
            "all_nan": [np.nan, np.nan, np.nan],
            "feature1": [1.0, 2.0, 3.0],
            "target": [0, 1, 0]
        })

        test_df = pd.DataFrame({
            "custId": [4, 5],
            "all_nan": [np.nan, np.nan],
            "feature1": [4.0, 5.0]
        })

        engineer = FeatureEngineer()
        # Should handle gracefully
        X_train, y_train, X_test, _, _, _ = engineer.build_features(train_df, test_df)

        assert X_train.shape[0] == 3
        assert X_test.shape[0] == 2
