"""Integration tests for prediction (requires a Production model)."""
import pytest

from src.predict import predict

SAMPLE = {
    "MedInc":     8.3252,
    "HouseAge":   41.0,
    "AveRooms":   6.984127,
    "AveBedrms":  1.023810,
    "Population": 322.0,
    "AveOccup":   2.555556,
    "Latitude":   37.88,
    "Longitude": -122.23,
}


def test_predict_returns_float(production_model):
    result = predict(SAMPLE)
    assert isinstance(result, float)


def test_predict_positive_value(production_model):
    result = predict(SAMPLE)
    assert result > 0, "Predicted house value must be positive"


def test_predict_plausible_range(production_model):
    result = predict(SAMPLE)
    # Values are in units of $100 k; California median is roughly $2–$5
    assert 0.5 < result < 15.0, f"Implausible prediction: {result}"


def test_predict_different_inputs_differ(production_model):
    cheap = SAMPLE.copy()
    cheap["MedInc"] = 1.0
    cheap["Latitude"] = 32.0

    expensive = SAMPLE.copy()
    expensive["MedInc"] = 15.0
    expensive["Latitude"] = 37.88

    assert predict(cheap) < predict(expensive), (
        "Higher income / better location should yield higher price"
    )
