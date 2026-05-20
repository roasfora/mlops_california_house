"""
Standalone runner — executes the full pipeline without Airflow.

Usage:
    python run_pipeline.py
"""
import logging
import os
import sys

# Suppress MLflow's "env vars used during inference" info message
os.environ.setdefault("MLFLOW_RECORD_ENV_VARS_IN_MODEL_LOGGING", "false")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

from src.train import train
from src.promote import promote_best_model

if __name__ == "__main__":
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("Starting California Housing training pipeline")
    logger.info("=" * 60)

    run_id = train()
    logger.info("Training complete. MLflow run_id: %s", run_id)

    promote_best_model(metric="rmse")
    logger.info("Done. Open the MLflow UI to inspect results.")
    logger.info("  mlflow ui --backend-store-uri mlruns")
