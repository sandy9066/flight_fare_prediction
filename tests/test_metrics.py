import pytest

from src.evaluation.metrics import calculate_regression_metrics


def test_perfect_predictions():
    actual = [1000, 2000, 3000]
    predicted = [1000, 2000, 3000]

    result = calculate_regression_metrics(actual, predicted)

    assert result["MAE"] == 0
    assert result["RMSE"] == 0
    assert result["Median_AE"] == 0
    assert result["WAPE_Percent"] == 0
    assert result["R2"] == 1


def test_known_prediction_errors():
    actual = [1000, 2000, 3000, 4000]
    predicted = [1100, 1900, 2900, 4100]

    result = calculate_regression_metrics(actual, predicted)

    assert result["MAE"] == 100
    assert result["RMSE"] == 100
    assert result["Median_AE"] == 100
    assert result["WAPE_Percent"] == 4


def test_invalid_input_lengths():
    with pytest.raises(ValueError):
        calculate_regression_metrics([1000, 2000], [1000])


def test_empty_input():
    with pytest.raises(ValueError):
        calculate_regression_metrics([], [])