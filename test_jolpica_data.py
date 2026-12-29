import pandas as pd
import pytest

from jolpica_data import (
    _parse_results,
    _parse_quali,
    _validate_race_data,
    RESULT_COLS,
    QUALI_COLS,
)


def test_parse_results():
    races = [{
        "round": "1",
        "raceName": "Test Grand Prix",
        "Circuit": {"circuitId": "test_circuit"},
        "Results": [{
            "grid": "2",
            "position": "1",
            "status": "Finished",
            "Driver": {
                "code": "VER",
                "givenName": "Max",
                "familyName": "Verstappen",
            },
            "Constructor": {"name": "Red Bull"},
        }],
    }]

    result = _parse_results(2025, races)

    assert len(result) == 1
    assert result.iloc[0]["DriverCode"] == "VER"
    assert result.iloc[0]["FinishPosition"] == 1
    assert result.iloc[0]["Team"] == "Red Bull"


def test_parse_qualifying():
    races = [{
        "round": "1",
        "QualifyingResults": [{
            "position": "1",
            "Driver": {
                "code": "VER",
                "givenName": "Max",
                "familyName": "Verstappen",
            },
            "Constructor": {"name": "Red Bull"},
        }],
    }]

    result = _parse_quali(2025, races)

    assert len(result) == 1
    assert result.iloc[0]["DriverCode"] == "VER"
    assert result.iloc[0]["QualifyingPosition"] == 1


def test_duplicate_race_driver_records_are_rejected():
    df = pd.DataFrame([
        [2025, 1, "VER"],
        [2025, 1, "VER"],
    ], columns=["Season", "Round", "DriverCode"])

    with pytest.raises(ValueError, match="duplicate"):
        _validate_race_data(
            df,
            ["Season", "Round", "DriverCode"],
            "test data",
        )


def test_missing_required_columns_are_rejected():
    df = pd.DataFrame({"Season": [2025]})

    with pytest.raises(ValueError, match="missing required columns"):
        _validate_race_data(
            df,
            RESULT_COLS,
            "test results",
        )
