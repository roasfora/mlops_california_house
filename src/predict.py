"""Load the production model from MLflow and run inference."""
import logging

import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow.tracking import MlflowClient

import src.config as cfg
from src.data import FEATURE_COLS

logger = logging.getLogger(__name__)

_model = None  # module-level singleton -- loaded once, reused on every request


def load_production_model():
    """Load model via 'production' alias; fall back to latest version if unset."""
    global _model
    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)

    try:
        # Aliases replace deprecated stages (MLflow >= 2.9)
        model_uri = f"models:/{cfg.MODEL_NAME}@production"
        _model = mlflow.pyfunc.load_model(model_uri)
        logger.info("Loaded model '%s' (alias: production)", cfg.MODEL_NAME)
    except Exception:
        # Fall back to the latest version during development (before first promotion)
        client = MlflowClient()
        versions = client.search_model_versions(f"name='{cfg.MODEL_NAME}'")
        if not versions:
            raise RuntimeError(
                f"No model registered as '{cfg.MODEL_NAME}'. Run training first."
            )
        latest = max(versions, key=lambda v: int(v.version))
        model_uri = f"models:/{cfg.MODEL_NAME}/{latest.version}"
        _model = mlflow.pyfunc.load_model(model_uri)
        logger.warning(
            "No 'production' alias found -- loaded latest version %s instead.",
            latest.version,
        )

    return _model


def _get_model():
    if _model is None:
        load_production_model()
    return _model


def predict(features: dict) -> float:
    """Return the predicted median house value (in $100 k) for a single district."""
    model = _get_model()
    df = pd.DataFrame([features])[FEATURE_COLS]
    result = model.predict(df)
    return float(result[0])
