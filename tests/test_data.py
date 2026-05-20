"""Unit tests for data loading and splitting."""
import pandas as pd
import pytest

from src.data import FEATURE_COLS, TARGET_COL, load_raw_data, split_data


@pytest.fixture(scope="module")
def raw_df():
    return load_raw_data()


def test_load_returns_dataframe(raw_df):
    assert isinstance(raw_df, pd.DataFrame)
    assert len(raw_df) > 0


def test_load_has_expected_columns(raw_df):
    for col in FEATURE_COLS + [TARGET_COL]:
        assert col in raw_df.columns, f"Missing column: {col}"


def test_load_no_nulls(raw_df):
    assert not raw_df.isnull().any().any()


def test_split_sizes(raw_df):
    X_train, X_test, y_train, y_test = split_data(raw_df)
    total = len(X_train) + len(X_test)
    assert total == len(raw_df)
    # Test fraction should be within 1 % of configured value
    assert abs(len(X_test) / total - 0.2) < 0.01


def test_split_no_nulls(raw_df):
    X_train, X_test, _, _ = split_data(raw_df)
    assert not X_train.isnull().any().any()
    assert not X_test.isnull().any().any()


def test_split_is_deterministic(raw_df):
    _, X_test_a, _, _ = split_data(raw_df)
    _, X_test_b, _, _ = split_data(raw_df)
    pd.testing.assert_frame_equal(X_test_a.reset_index(drop=True),
                                  X_test_b.reset_index(drop=True))
