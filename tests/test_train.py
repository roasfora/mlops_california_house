"""Integration tests for the training pipeline."""
import mlflow
import pytest

import src.config as cfg


def test_train_returns_run_id(trained_run_id):
    assert isinstance(trained_run_id, str)
    assert len(trained_run_id) > 0


def test_train_logs_all_metrics(trained_run_id):
    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    client = mlflow.tracking.MlflowClient()
    run = client.get_run(trained_run_id)

    for metric in ("rmse", "mae", "r2"):
        assert metric in run.data.metrics, f"Missing metric: {metric}"


def test_rmse_is_positive(trained_run_id):
    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    client = mlflow.tracking.MlflowClient()
    metrics = client.get_run(trained_run_id).data.metrics
    assert metrics["rmse"] > 0


def test_r2_is_reasonable(trained_run_id):
    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    client = mlflow.tracking.MlflowClient()
    metrics = client.get_run(trained_run_id).data.metrics
    # With max_depth=6 (config.yaml) a value above 0.65 is expected.
    # Raise max_depth to 10+ in config.yaml to push this above 0.80.
    assert metrics["r2"] > 0.65, f"R2 too low: {metrics['r2']:.4f}"


def test_model_registered(trained_run_id):
    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    client = mlflow.tracking.MlflowClient()
    versions = client.search_model_versions(f"name='{cfg.MODEL_NAME}'")
    assert len(versions) > 0, "No model version registered after training"
