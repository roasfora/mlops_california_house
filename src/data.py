"""Load the California Housing dataset and split it into train/test sets."""
import logging

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

import src.config as cfg

logger = logging.getLogger(__name__)

TARGET_COL  = "MedHouseVal"
FEATURE_COLS = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]


def load_raw_data() -> pd.DataFrame:
    """Fetch dataset from sklearn and persist it to data/raw/."""
    cfg.DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Fetching California Housing dataset from sklearn...")
    housing = fetch_california_housing(as_frame=True)
    df: pd.DataFrame = housing.frame  # already has clean column names

    raw_path = cfg.DATA_RAW_DIR / "california_housing.csv"
    df.to_csv(raw_path, index=False)
    logger.info("Raw data saved -> %s  (shape %s)", raw_path, df.shape)
    return df


def split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split into train/test, persist CSVs, and return the four arrays."""
    cfg.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg.TEST_SIZE,
        random_state=cfg.RANDOM_SEED,
    )

    train_df = X_train.assign(**{TARGET_COL: y_train})
    test_df  = X_test.assign(**{TARGET_COL: y_test})
    train_df.to_csv(cfg.DATA_PROCESSED_DIR / "train.csv", index=False)
    test_df.to_csv(cfg.DATA_PROCESSED_DIR  / "test.csv",  index=False)

    logger.info(
        "Split complete -- train: %d rows | test: %d rows",
        len(X_train), len(X_test),
    )
    return X_train, X_test, y_train, y_test
