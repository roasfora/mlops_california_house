"""Central configuration — reads config.yaml and exposes typed constants."""
import os
import yaml
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_yaml() -> dict:
    with open(BASE_DIR / "config.yaml") as f:
        return yaml.safe_load(f)


_cfg = _load_yaml()

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_RAW_DIR       = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR         = BASE_DIR / "models"
ARTIFACTS_DIR      = BASE_DIR / "artifacts"
MLRUNS_DIR         = BASE_DIR / "mlruns"

# ── MLflow ─────────────────────────────────────────────────────────────────────
# MLFLOW_TRACKING_URI can be overridden by the env var (useful in Docker).
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    MLRUNS_DIR.as_uri(),   # file:///C:/... on Windows, file:///app/... in Docker
)
EXPERIMENT_NAME = _cfg["mlflow"]["experiment_name"]
MODEL_NAME      = _cfg["mlflow"]["model_name"]

# ── Data split ─────────────────────────────────────────────────────────────────
TEST_SIZE   = float(_cfg["data"]["test_size"])
RANDOM_SEED = int(_cfg["data"]["random_seed"])

# ── Model hyperparameters ──────────────────────────────────────────────────────
MODEL_PARAMS: dict = _cfg["model"]["params"]
