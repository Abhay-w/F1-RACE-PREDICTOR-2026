import numpy as np
import pandas as pd
import pytest

from modeling import (
    CONFIGS,
    calculate_mae,
    walk_forward_validation,
)


def make_dataset():
    rows = []

    for season in range(2018, 2026):
        for round_no in range(1, 4):
            for driver_no in range(1, 6):
                rows.append({
                    "Season": season,
                    "Round": round_no,
                    "DriverCode": f"D{driver_no}",
                    "FinishPosition": driver_no,
                    "DriverFormFinish": driver_no + 0.5,
                    "TeamFormFinish": driver_no + 1.0,
                    "CircuitFormFinish": driver_no + 0.2,
                    "DriverDnfRate": 0.1,
                    "QualifyingPosition": driver_no,
                })

    return pd.DataFrame(rows)


def test_configurations_have_correct_baselines():
    assert CONFIGS["grid"]["baseline"] == "QualifyingPosition"
    assert CONFIGS["form"]["baseline"] == "DriverFormFinish"


def test_mae_calculation():
    actual = pd.Series([1, 2, 3])
    predicted = pd.Series([2, 2, 5])

    assert calculate_mae(actual, predicted) == pytest.approx(1.0)


def test_mae_ignores_missing_values():
    actual = pd.Series([1, 2, np.nan])
    predicted = pd.Series([2, 2, 5])

    assert calculate_mae(actual, predicted) == pytest.approx(0.5)


def test_walk_forward_uses_expected_seasons():
    frame = make_dataset()

    result = walk_forward_validation(frame, "grid")

    assert result["seasons_evaluated"] == [
        2021, 2022, 2023, 2024, 2025
    ]


def test_walk_forward_returns_metrics():
    frame = make_dataset()

    result = walk_forward_validation(frame, "grid")

    assert "overall_model_metrics" in result
    assert "overall_baseline_metrics" in result
    assert "overall_paired_difference" in result
    assert len(result["season_results"]) == 5


def test_form_model_uses_fair_baseline():
    frame = make_dataset()

    result = walk_forward_validation(frame, "form")

    assert result["baseline"] == "DriverFormFinish"
    assert result["baseline_name"] == "driver_form_order"


def test_future_seasons_are_not_used_for_training():
    frame = make_dataset()

    result = walk_forward_validation(frame, "grid")

    for item in result["season_results"]:
        assert item["training_period"].endswith(
            str(item["season"] - 1)
        ) 
