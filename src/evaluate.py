"""Regression evaluation metrics."""
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Return RMSE, MAE and R² for *model* on the test set."""
    y_pred = model.predict(X_test)

    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "mae":  float(mean_absolute_error(y_test, y_pred)),
        "r2":   float(r2_score(y_test, y_pred)),
    }

    logger.info(
        "Metrics -- RMSE: %.4f | MAE: %.4f | R2: %.4f",
        metrics["rmse"], metrics["mae"], metrics["r2"],
    )
    return metrics
