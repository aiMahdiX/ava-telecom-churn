"""
Main Application Entry Point

This module provides the main interface for running the complete
customer churn prediction pipeline.
"""

import logging
import argparse
from pathlib import Path
from typing import Optional

from src.data_loader import load_datasets
from src.feature_engineering import FeatureEngineer
from src.model_training import ModelTrainer
from src.prediction import PredictionEngine

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_pipeline(
    data_dir: str = "data",
    train_file: str = "train.csv",
    test_file: str = "test.csv",
    output_dir: str = "output",
    n_cv_folds: int = 5,
) -> None:
    """
    Run the complete churn prediction pipeline.

    Args:
        data_dir: Directory containing data files
        train_file: Name of training file
        test_file: Name of test file
        output_dir: Directory for output files
        n_cv_folds: Number of cross-validation folds
    """
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")

    # ======================== STEP 1: Load Data ========================
    logger.info("=" * 60)
    logger.info("STEP 1: Loading Data")
    logger.info("=" * 60)

    try:
        train_df, test_df = load_datasets(data_dir, train_file, test_file)
    except FileNotFoundError as e:
        logger.error(f"Failed to load data: {e}")
        raise

    # ======================== STEP 2: Feature Engineering ========================
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: Feature Engineering")
    logger.info("=" * 60)

    feature_engineer = FeatureEngineer(
        text_max_features=5000,
        svd_components=50,
        text_ngram_range=(1, 2),
    )

    X_train, y_train, X_test, train_ids, test_ids, metadata = feature_engineer.build_features(
        train_df, test_df
    )

    logger.info(f"X_train shape: {X_train.shape}")
    logger.info(f"X_test shape: {X_test.shape}")
    if y_train is not None:
        logger.info(f"Target distribution: {sum(y_train)} positive, {len(y_train) - sum(y_train)} negative")

    # ======================== STEP 3: Model Training ========================
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3: Model Training")
    logger.info("=" * 60)

    model_trainer = ModelTrainer(
        n_splits=n_cv_folds,
        use_lightgbm=True,
        random_state=42,
    )

    test_predictions, models = model_trainer.train(X_train, y_train, X_test)

    if y_train is not None:
        metrics = model_trainer.evaluate(y_train)
        logger.info(f"Evaluation Results: {metrics}")

    # ======================== STEP 4: Generate Predictions ========================
    logger.info("\n" + "=" * 60)
    logger.info("STEP 4: Generating Predictions")
    logger.info("=" * 60)

    prediction_engine = PredictionEngine(models, metadata)

    # Create submission
    submission_path = f"{output_dir}/submission.csv"
    submission_df = prediction_engine.create_submission(
        test_predictions,
        test_ids,
        output_path=submission_path,
    )

    # Save model
    model_path = f"{output_dir}/model.pkl"
    prediction_engine.save_model(models, metadata, output_path=model_path)

    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("=" * 60)
    logger.info(f"Submission: {submission_path}")
    logger.info(f"Model: {model_path}")


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description="Ava Telecom Customer Churn Prediction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --data-dir data
  python main.py --data-dir data --output-dir results --cv-folds 10
        """,
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing train.csv and test.csv (default: data)",
    )
    parser.add_argument(
        "--train-file",
        type=str,
        default="train.csv",
        help="Name of training file (default: train.csv)",
    )
    parser.add_argument(
        "--test-file",
        type=str,
        default="test.csv",
        help="Name of test file (default: test.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory for output files (default: output)",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds (default: 5)",
    )

    args = parser.parse_args()

    try:
        run_pipeline(
            data_dir=args.data_dir,
            train_file=args.train_file,
            test_file=args.test_file,
            output_dir=args.output_dir,
            n_cv_folds=args.cv_folds,
        )
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
