"""
Data Loading Module

This module handles loading and validation of training and test datasets.
It supports multiple data formats and provides robust error handling.
"""

import os
import logging
from typing import Tuple, Optional
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class DataLoader:
    """Load and manage training and test datasets."""

    def __init__(self, data_dir: str = "data"):
        """
        Initialize DataLoader.

        Args:
            data_dir: Directory containing data files
        """
        self.data_dir = data_dir

    def load_data(
        self, train_filename: str = "train.csv", test_filename: str = "test.csv"
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load training and test datasets.

        Args:
            train_filename: Name of training file
            test_filename: Name of test file

        Returns:
            Tuple of (train_df, test_df)

        Raises:
            FileNotFoundError: If data files cannot be found
            ValueError: If data is invalid
        """
        train_path = self._find_file(train_filename)
        test_path = self._find_file(test_filename)

        logger.info(f"Loading training data from {train_path}")
        train_df = pd.read_csv(train_path)

        logger.info(f"Loading test data from {test_path}")
        test_df = pd.read_csv(test_path)

        self._validate_data(train_df, test_df)

        logger.info(f"Data loaded successfully. Train shape: {train_df.shape}, "
                   f"Test shape: {test_df.shape}")

        return train_df, test_df

    def _find_file(self, filename: str) -> str:
        """
        Find file in multiple possible locations.

        Args:
            filename: Name of file to find

        Returns:
            Full path to file

        Raises:
            FileNotFoundError: If file cannot be found
        """
        possible_paths = [
            os.path.join(self.data_dir, filename),
            filename,
            os.path.join(os.getcwd(), filename),
            os.path.join(os.path.dirname(__file__), "..", self.data_dir, filename),
        ]

        for path in possible_paths:
            if os.path.exists(path):
                logger.debug(f"Found file at: {path}")
                return path

        logger.error(f"File {filename} not found in any of: {possible_paths}")
        raise FileNotFoundError(
            f"File {filename} not found. Searched in: {', '.join(possible_paths)}"
        )

    @staticmethod
    def _validate_data(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
        """
        Validate data integrity.

        Args:
            train_df: Training dataframe
            test_df: Test dataframe

        Raises:
            ValueError: If data is invalid
        """
        if train_df.empty:
            raise ValueError("Training data is empty")
        if test_df.empty:
            raise ValueError("Test data is empty")

        logger.info(f"Training data columns: {list(train_df.columns)}")
        logger.info(f"Test data columns: {list(test_df.columns)}")


def load_datasets(
    data_dir: str = "data",
    train_filename: str = "train.csv",
    test_filename: str = "test.csv",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to load datasets.

    Args:
        data_dir: Directory containing data files
        train_filename: Name of training file
        test_filename: Name of test file

    Returns:
        Tuple of (train_df, test_df)
    """
    loader = DataLoader(data_dir)
    return loader.load_data(train_filename, test_filename)
