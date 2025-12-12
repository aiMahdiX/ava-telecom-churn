"""
Model Training Module

This module handles model training with cross-validation and ensemble methods.
Supports both LightGBM and RandomForest classifiers.
"""

import logging
from typing import List, Dict, Tuple, Optional
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix

logger = logging.getLogger(__name__)

# Try to import LightGBM; fallback to RandomForest if unavailable
try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False
    logger.warning("LightGBM not available, using RandomForest instead")


class ModelTrainer:
    """Train and evaluate machine learning models."""

    def __init__(
        self,
        n_splits: int = 5,
        use_lightgbm: bool = True,
        random_state: int = 42,
    ):
        """
        Initialize ModelTrainer.

        Args:
            n_splits: Number of cross-validation splits
            use_lightgbm: Whether to use LightGBM if available
            random_state: Random state for reproducibility
        """
        self.n_splits = n_splits
        self.use_lightgbm = use_lightgbm and LGB_AVAILABLE
        self.random_state = random_state
        self.models = []
        self.oof_predictions = None
        self.oof_scores = None

    def train(
        self,
        X_train: np.ndarray,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, List]:
        """
        Train model with cross-validation.

        Args:
            X_train: Training features
            y_train: Training labels (required for supervised learning)
            X_test: Test features (optional)

        Returns:
            Tuple of (test_predictions, trained_models)

        Raises:
            ValueError: If y_train is None
        """
        if y_train is None:
            raise ValueError("y_train is required for model training")

        logger.info(f"Starting training with {self.n_splits}-fold cross-validation")
        logger.info(f"Using {'LightGBM' if self.use_lightgbm else 'RandomForest'}")

        # Initialize cross-validation
        skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state,
        )

        # Initialize predictions
        self.oof_predictions = np.zeros(X_train.shape[0])
        test_predictions = np.zeros(X_test.shape[0]) if X_test is not None else None

        # Cross-validation training loop
        for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            logger.info(f"Training fold {fold + 1}/{self.n_splits}")

            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]

            # Train model
            model = self._train_fold(X_tr, y_tr, X_val, y_val, fold)
            self.models.append(model)

            # Make predictions
            if hasattr(model, "predict_proba"):
                val_pred = model.predict_proba(X_val)[:, 1]
                if X_test is not None:
                    test_pred = model.predict_proba(X_test)[:, 1]
            else:
                val_pred = model.predict(X_val)
                if X_test is not None:
                    test_pred = model.predict(X_test)

            self.oof_predictions[val_idx] = val_pred
            if X_test is not None:
                test_predictions += test_pred / self.n_splits

        # Calculate OOF score
        self.oof_scores = roc_auc_score(y_train, self.oof_predictions)
        logger.info(f"OOF ROC AUC Score: {self.oof_scores:.5f}")

        return test_predictions, self.models

    def _train_fold(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        fold: int,
    ):
        """Train a single fold."""
        if self.use_lightgbm:
            return self._train_lightgbm(X_train, y_train, X_val, y_val, fold)
        else:
            return self._train_randomforest(X_train, y_train, X_val, y_val, fold)

    @staticmethod
    def _train_lightgbm(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        fold: int,
    ):
        """Train LightGBM model."""
        clf = lgb.LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.05,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )

        try:
            # Try modern callback-based early stopping
            clf.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(50)],
            )
        except TypeError:
            # Fallback for older LightGBM versions
            clf.fit(X_train, y_train)

        return clf

    @staticmethod
    def _train_randomforest(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        fold: int,
    ):
        """Train RandomForest model."""
        clf = RandomForestClassifier(
            n_estimators=300,
            n_jobs=-1,
            random_state=42,
            max_depth=15,
        )
        clf.fit(X_train, y_train)
        return clf

    def evaluate(self, y_true: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance.

        Args:
            y_true: True labels

        Returns:
            Dictionary of evaluation metrics
        """
        if self.oof_predictions is None:
            raise ValueError("Model has not been trained yet")

        metrics = {
            "roc_auc": roc_auc_score(y_true, self.oof_predictions),
        }

        logger.info(f"Evaluation metrics: {metrics}")
        return metrics

    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from trained models."""
        if not self.models:
            raise ValueError("No models trained")

        importances = {}
        for model in self.models:
            if hasattr(model, "feature_importances_"):
                for i, importance in enumerate(model.feature_importances_):
                    if i not in importances:
                        importances[i] = 0
                    importances[i] += importance / len(self.models)

        return importances
