"""
Prediction Module

This module handles making predictions and generating submission files.
"""

import logging
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import joblib

logger = logging.getLogger(__name__)


class PredictionEngine:
    """Handle prediction generation and output."""

    def __init__(self, models: list, metadata: Dict[str, Any]):
        """
        Initialize PredictionEngine.

        Args:
            models: Trained model instances
            metadata: Feature engineering metadata
        """
        self.models = models
        self.metadata = metadata
        logger.info("PredictionEngine initialized")

    def predict(self, X: np.ndarray, return_proba: bool = True) -> np.ndarray:
        """
        Make predictions.

        Args:
            X: Feature matrix
            return_proba: Whether to return probabilities

        Returns:
            Predictions array
        """
        if not self.models:
            raise ValueError("No models available for prediction")

        predictions = np.zeros(X.shape[0])

        for model in self.models:
            if return_proba and hasattr(model, "predict_proba"):
                predictions += model.predict_proba(X)[:, 1] / len(self.models)
            else:
                predictions += model.predict(X) / len(self.models)

        return predictions

    def create_submission(
        self,
        predictions: np.ndarray,
        ids: np.ndarray,
        output_path: str = "submission.csv",
    ) -> pd.DataFrame:
        """
        Create submission dataframe.

        Args:
            predictions: Model predictions
            ids: Customer IDs
            output_path: Path to save submission file

        Returns:
            Submission dataframe
        """
        # Clip predictions to [0, 1]
        predictions_clipped = np.clip(predictions, 0, 1)

        submission = pd.DataFrame(
            {
                "custId": ids,
                "custExit": predictions_clipped,
            }
        )

        submission.to_csv(output_path, index=False)
        logger.info(f"Submission saved to {output_path}")
        logger.info(f"Submission shape: {submission.shape}")
        logger.info(f"\nSubmission preview:\n{submission.head()}")

        return submission

    @staticmethod
    def save_model(models: list, metadata: Dict[str, Any], output_path: str = "model.pkl") -> None:
        """
        Save trained models and metadata.

        Args:
            models: Trained models
            metadata: Feature engineering metadata
            output_path: Path to save model file
        """
        artifact = {
            "models": models,
            "metadata": metadata,
        }
        joblib.dump(artifact, output_path)
        logger.info(f"Model saved to {output_path}")

    @staticmethod
    def load_model(model_path: str = "model.pkl") -> tuple:
        """
        Load trained models and metadata.

        Args:
            model_path: Path to model file

        Returns:
            Tuple of (models, metadata)
        """
        artifact = joblib.load(model_path)
        logger.info(f"Model loaded from {model_path}")
        return artifact["models"], artifact["metadata"]
