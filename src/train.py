"""Train the model, log everything to MLflow, and register it."""
import json
import logging

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import src.config as cfg
from src.data import load_raw_data, split_data
from src.evaluate import evaluate_model

logger = logging.getLogger(__name__)


def train() -> str:
    """Run the full train -> evaluate -> register cycle. Returns the MLflow run_id."""
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(cfg.EXPERIMENT_NAME)

    df = load_raw_data()
    X_train, X_test, y_train, y_test = split_data(df)

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        logger.info("MLflow run started - run_id: %s", run_id)

        # ── Log hyperparameters ────────────────────────────────────────────────
        mlflow.log_params(cfg.MODEL_PARAMS)
        mlflow.log_param("test_size",   cfg.TEST_SIZE)
        mlflow.log_param("random_seed", cfg.RANDOM_SEED)

        # ── Build and train pipeline ───────────────────────────────────────────
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model",  RandomForestRegressor(**cfg.MODEL_PARAMS)),
        ])
        pipeline.fit(X_train, y_train)
        logger.info("Training complete.")

        # ── Evaluate ───────────────────────────────────────────────────────────
        metrics = evaluate_model(pipeline, X_test, y_test)
        mlflow.log_metrics(metrics)

        # Persist metrics as a JSON artifact so CI/CD can read it later
        metrics_path = cfg.ARTIFACTS_DIR / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        mlflow.log_artifact(str(metrics_path), artifact_path="evaluation")

        # ── Register model ─────────────────────────────────────────────────────
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            registered_model_name=cfg.MODEL_NAME,
            input_example=X_train.iloc[:5],   # enables auto-signature inference
        )
        logger.info("Model registered as '%s' (run_id: %s)", cfg.MODEL_NAME, run_id)

    return run_id
