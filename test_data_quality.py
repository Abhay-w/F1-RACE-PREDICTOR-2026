import pandas as pd
import pytest

from jolpica_data import _validate_race_data


def test_valid_historical_data():
    df = pd.DataFrame({
        "Season": [2022, 2023, 2024],
        "Round": [1, 1, 1],
        "DriverCode": ["VER", "VER", "VER"],
        "FinishPosition": [1, 2, 1],
    })

    result = _validate_race_data(
        df,
        ["Season", "Round", "DriverCode"],
        "historical data",
    )

    assert len(result) == 3


def test_duplicate_driver_records_are_rejected():
    df = pd.DataFrame({
        "Season": [2025, 2025],
        "Round": [1, 1],
        "DriverCode": ["VER", "VER"],
    })

    with pytest.raises(ValueError, match="duplicate"):
        _validate_race_data(
            df,
            ["Season", "Round", "DriverCode"],
            "historical data",
        )


def test_missing_driver_codes_are_removed():
    df = pd.DataFrame({
        "Season": [2025, 2025],
        "Round": [1, 1],
        "DriverCode": ["VER", None],
    })

    result = _validate_race_data(
        df,
        ["Season", "Round", "DriverCode"],
        "historical data",
    )

    assert len(result) == 1
    assert result.iloc[0]["DriverCode"] == "VER"


def test_invalid_rounds_are_removed():
    df = pd.DataFrame({
        "Season": [2025, 2025],
        "Round": [1, 0],
        "DriverCode": ["VER", "HAM"],
    })

    result = _validate_race_data(
        df,
        ["Season", "Round", "DriverCode"],
        "historical data",
    )

    assert len(result) == 1


def test_missing_required_columns_raise_error():
    df = pd.DataFrame({
        "Season": [2025],
    })

    with pytest.raises(ValueError, match="missing required columns"):
        _validate_race_data(
            df,
            ["Season", "Round", "DriverCode"],
            "historical data",
        )
