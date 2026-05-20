"""Promote the best registered model version using MLflow aliases."""
import logging

import mlflow
from mlflow.tracking import MlflowClient

import src.config as cfg

logger = logging.getLogger(__name__)

PRODUCTION_ALIAS = "production"


def promote_best_model(metric: str = "rmse") -> None:
    """Compare all registered versions by *metric* and assign the 'production' alias."""
    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    client = MlflowClient()

    versions = client.search_model_versions(f"name='{cfg.MODEL_NAME}'")
    if not versions:
        raise ValueError(
            f"No versions found for model '{cfg.MODEL_NAME}'. "
            "Run training at least once first."
        )

    # Lower RMSE / MAE is better; higher R2 is better (negate to minimise).
    def _score(v):
        run_metrics = client.get_run(v.run_id).data.metrics
        raw = run_metrics.get(metric, float("inf"))
        return -raw if metric == "r2" else raw

    best = min(versions, key=_score)
    best_score = client.get_run(best.run_id).data.metrics.get(metric, float("nan"))

    # Aliases replace deprecated stages (MLflow >= 2.9)
    client.set_registered_model_alias(
        name=cfg.MODEL_NAME,
        alias=PRODUCTION_ALIAS,
        version=best.version,
    )
    logger.info(
        "Version %s assigned alias '%s' -- %s: %.4f",
        best.version, PRODUCTION_ALIAS, metric, best_score,
    )
