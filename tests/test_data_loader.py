"""
Unit tests for data_loader module
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import os
from src.data_loader import DataLoader, load_datasets


@pytest.fixture
def temp_data_dir():
    """Create temporary directory with sample data files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create sample train data
        train_data = pd.DataFrame({
            "custId": [1, 2, 3, 4, 5],
            "feature1": [0.5, 0.6, 0.7, 0.8, 0.9],
            "feature2": ["A", "B", "A", "C", "B"],
            "custExit": [0, 1, 0, 1, 0]
        })
        train_data.to_csv(os.path.join(tmpdir, "train.csv"), index=False)

        # Create sample test data
        test_data = pd.DataFrame({
            "custId": [6, 7, 8],
            "feature1": [0.55, 0.65, 0.75],
            "feature2": ["A", "B", "C"]
        })
        test_data.to_csv(os.path.join(tmpdir, "test.csv"), index=False)

        yield tmpdir


class TestDataLoader:
    """Test cases for DataLoader class."""

    def test_init(self):
        """Test DataLoader initialization."""
        loader = DataLoader("data")
        assert loader.data_dir == "data"

    def test_load_data_success(self, temp_data_dir):
        """Test successful data loading."""
        loader = DataLoader(temp_data_dir)
        train_df, test_df = loader.load_data()

        assert train_df is not None
        assert test_df is not None
        assert len(train_df) == 5
        assert len(test_df) == 3
        assert list(train_df.columns) == ["custId", "feature1", "feature2", "custExit"]

    def test_load_data_invalid_directory(self):
        """Test loading from invalid directory."""
        loader = DataLoader("/nonexistent/path")
        with pytest.raises(FileNotFoundError):
            loader.load_data()

    def test_validate_empty_train_data(self, temp_data_dir):
        """Test validation of empty training data."""
        # Create empty CSV
        empty_train = pd.DataFrame()
        empty_train.to_csv(os.path.join(temp_data_dir, "train.csv"), index=False)

        loader = DataLoader(temp_data_dir)
        with pytest.raises(ValueError):
            loader.load_data()

    def test_load_datasets_function(self, temp_data_dir):
        """Test convenience function load_datasets."""
        train_df, test_df = load_datasets(temp_data_dir)

        assert train_df is not None
        assert test_df is not None
        assert len(train_df) == 5
        assert len(test_df) == 3


class TestDataLoaderEdgeCases:
    """Test edge cases and error handling."""

    def test_missing_test_file(self, temp_data_dir):
        """Test handling of missing test file."""
        os.remove(os.path.join(temp_data_dir, "test.csv"))

        loader = DataLoader(temp_data_dir)
        with pytest.raises(FileNotFoundError):
            loader.load_data()

    def test_custom_filenames(self, temp_data_dir):
        """Test loading with custom filenames."""
        # Rename files
        os.rename(
            os.path.join(temp_data_dir, "train.csv"),
            os.path.join(temp_data_dir, "training.csv")
        )
        os.rename(
            os.path.join(temp_data_dir, "test.csv"),
            os.path.join(temp_data_dir, "testing.csv")
        )

        loader = DataLoader(temp_data_dir)
        train_df, test_df = loader.load_data("training.csv", "testing.csv")

        assert len(train_df) == 5
        assert len(test_df) == 3
