"""Shared pytest fixtures."""
import pytest

from src.train import train
from src.promote import promote_best_model


@pytest.fixture(scope="session")
def trained_run_id():
    """Train once per test session and return the MLflow run_id."""
    return train()


@pytest.fixture(scope="session")
def production_model(trained_run_id):
    """Promote the model trained in this session and return its run_id."""
    promote_best_model(metric="rmse")
    return trained_run_id
