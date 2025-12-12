"""
Feature Engineering Module

This module provides robust feature engineering and preprocessing capabilities,
including text vectorization, categorical encoding, and numerical imputation.
"""

import logging
from typing import Dict, Tuple, Any, Optional, List
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Handle all feature engineering and preprocessing operations."""

    def __init__(
        self,
        text_max_features: int = 5000,
        svd_components: int = 50,
        text_ngram_range: Tuple[int, int] = (1, 2),
    ):
        """
        Initialize FeatureEngineer.

        Args:
            text_max_features: Maximum features for TF-IDF vectorization
            svd_components: Number of SVD components for dimensionality reduction
            text_ngram_range: N-gram range for text vectorization
        """
        self.text_max_features = text_max_features
        self.svd_components = svd_components
        self.text_ngram_range = text_ngram_range
        self.vectorizer = None
        self.svd = None
        self.label_encoders = {}

    def build_features(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray, np.ndarray, Dict]:
        """
        Build features from raw data.

        Args:
            train_df: Training dataframe
            test_df: Test dataframe

        Returns:
            Tuple of (X_train, y_train, X_test, train_ids, test_ids, metadata)
        """
        logger.info("Starting feature engineering pipeline")

        # Copy inputs to avoid modifying original data
        tr = train_df.copy().reset_index(drop=True)
        te = test_df.copy().reset_index(drop=True)

        # Extract IDs and target
        id_col, tr_ids, te_ids = self._extract_ids(tr, te)
        target_col, y_train = self._extract_target(tr)

        # Remove ID and target columns
        if id_col:
            tr = tr.drop(columns=[id_col])
            if id_col in te.columns:
                te = te.drop(columns=[id_col])
        if target_col:
            tr = tr.drop(columns=[target_col])

        # Process text features
        tr, te = self._process_text_features(tr, te)

        # Impute numerical values
        tr, te = self._impute_numerical(tr, te)

        # Encode categorical variables
        tr, te = self._encode_categorical(tr, te)

        # Align columns
        tr, te = self._align_columns(tr, te)

        # Create feature matrices
        feature_cols = sorted(tr.columns.tolist())
        X_train = tr[feature_cols].values.astype(np.float32)
        X_test = te[feature_cols].values.astype(np.float32)

        logger.info(f"Feature engineering complete. Final shapes: "
                   f"X_train={X_train.shape}, X_test={X_test.shape}")

        metadata = {
            "vectorizer": self.vectorizer,
            "svd": self.svd,
            "label_encoders": self.label_encoders,
            "feature_columns": feature_cols,
            "id_column": id_col,
            "target_column": target_col,
        }

        return X_train, y_train, X_test, tr_ids, te_ids, metadata

    @staticmethod
    def _extract_ids(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[Optional[str], np.ndarray, np.ndarray]:
        """Extract ID column."""
        id_candidates = ["custId", "cust_id", "id", "customerId", "customer_id"]
        id_col = None

        for col in id_candidates:
            if col in train_df.columns:
                id_col = col
                break

        if id_col:
            tr_ids = train_df[id_col].values
            te_ids = test_df[id_col].values if id_col in test_df.columns else np.arange(len(test_df))
            logger.info(f"Found ID column: {id_col}")
        else:
            tr_ids = np.arange(len(train_df))
            te_ids = np.arange(len(test_df))
            logger.warning("No ID column found, using index as IDs")

        return id_col, tr_ids, te_ids

    @staticmethod
    def _extract_target(train_df: pd.DataFrame) -> Tuple[Optional[str], Optional[np.ndarray]]:
        """Extract target column."""
        target_candidates = ["custExit", "exit", "target", "label", "churn"]
        target_col = None

        for col in target_candidates:
            if col in train_df.columns:
                target_col = col
                break

        if target_col:
            y = train_df[target_col].values
            logger.info(f"Found target column: {target_col}")
            return target_col, y
        else:
            logger.warning("No target column found")
            return None, None

    def _process_text_features(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Process text features with TF-IDF and SVD."""
        text_col = self._detect_text_column(train_df)

        if text_col and train_df[text_col].dtype == object:
            logger.info(f"Processing text column: {text_col}")

            # Fill missing values
            train_df[text_col] = train_df[text_col].fillna("").astype(str)
            test_df[text_col] = test_df[text_col].fillna("").astype(str)

            # TF-IDF vectorization
            self.vectorizer = TfidfVectorizer(
                max_features=self.text_max_features,
                ngram_range=self.text_ngram_range,
            )
            X_train_text = self.vectorizer.fit_transform(train_df[text_col])
            X_test_text = self.vectorizer.transform(test_df[text_col])

            logger.info(f"TF-IDF created {X_train_text.shape[1]} features")

            # SVD dimensionality reduction
            n_components = min(self.svd_components, X_train_text.shape[1] - 1 or 1)
            self.svd = TruncatedSVD(n_components=n_components, random_state=42)
            X_train_svd = self.svd.fit_transform(X_train_text)
            X_test_svd = self.svd.transform(X_test_text)

            logger.info(f"SVD reduced to {n_components} components")

            # Add SVD components to dataframe
            for i in range(X_train_svd.shape[1]):
                train_df[f"text_comp_{i}"] = X_train_svd[:, i]
                test_df[f"text_comp_{i}"] = X_test_svd[:, i]

            # Remove original text column
            train_df = train_df.drop(columns=[text_col])
            test_df = test_df.drop(columns=[text_col])

        return train_df, test_df

    @staticmethod
    def _detect_text_column(df: pd.DataFrame) -> Optional[str]:
        """Detect text column heuristically."""
        text_keywords = ["text", "transcript", "call", "conversation", "speech", "description", "comment"]

        for col in df.columns:
            if df[col].dtype == object:
                col_lower = col.lower()
                if any(keyword in col_lower for keyword in text_keywords):
                    return col

        return None

    @staticmethod
    def _impute_numerical(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Impute missing numerical values with median."""
        num_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()

        for col in num_cols:
            median_val = train_df[col].median()
            train_df[col] = train_df[col].fillna(median_val)
            if col in test_df.columns:
                test_df[col] = test_df[col].fillna(median_val)

        if num_cols:
            logger.info(f"Imputed {len(num_cols)} numerical columns")

        return train_df, test_df

    def _encode_categorical(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Encode categorical variables."""
        cat_cols = train_df.select_dtypes(include=["object", "category"]).columns.tolist()

        for col in cat_cols:
            le = LabelEncoder()

            # Handle missing values
            train_df[col] = train_df[col].fillna("__NAN__").astype(str)
            test_df[col] = test_df[col].fillna("__NAN__").astype(str) if col in test_df.columns else "__NAN__"

            # Fit on combined data to handle unseen values
            combined = pd.concat([train_df[col], test_df[col]], axis=0)
            le.fit(combined.astype(str))

            # Transform
            train_df[col] = le.transform(train_df[col].astype(str))
            test_df[col] = le.transform(test_df[col].astype(str)) if col in test_df.columns else 0

            self.label_encoders[col] = le

        if cat_cols:
            logger.info(f"Encoded {len(cat_cols)} categorical columns")

        return train_df, test_df

    @staticmethod
    def _align_columns(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Ensure train and test have same columns."""
        # Add missing columns
        for col in train_df.columns:
            if col not in test_df.columns:
                test_df[col] = 0

        for col in test_df.columns:
            if col not in train_df.columns:
                train_df[col] = 0

        # Align column order
        cols = sorted(train_df.columns.tolist())
        train_df = train_df[cols]
        test_df = test_df[cols]

        return train_df, test_df
