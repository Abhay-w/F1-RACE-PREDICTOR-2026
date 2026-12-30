Python

import numpy as np
import pandas as pd
import pytest

from form_features_v2 import (
    FORM_FEATURES_V2,
    GRID_FEATURES_V2,
    add_form_features_v2,
    grid_race_features_v2,
    next_race_features_v2,
)


def sample_history():
    rows = []

    results = [
        (2018, 1, "VER", "Red Bull", "monaco", 1, 2, "Finished"),
        (2018, 1, "PER", "Red Bull", "monaco", 5, 6, "Finished"),
        (2018, 1, "HAM", "Mercedes", "monaco", 2, 1, "Finished"),
        (2018, 1, "BOT", "Mercedes", "monaco", 4, 3, "Finished"),
        (2018, 2, "VER", "Red Bull", "silverstone", 3, 4, "Finished"),
        (2018, 2, "PER", "Red Bull", "silverstone", 7, 8, "Collision"),
        (2018, 2, "HAM", "Mercedes", "silverstone", 1, 2, "Finished"),
        (2018, 2, "BOT", "Mercedes", "silverstone", 5, 5, "Finished"),
        (2018, 3, "VER", "Red Bull", "monaco", 2, 3, "Finished"),
        (2018, 3, "PER", "Red Bull", "monaco", 8, 7, "Finished"),
        (2018, 3, "HAM", "Mercedes", "monaco", 4, 1, "Finished"),
        (2018, 3, "BOT", "Mercedes", "monaco", 6, 4, "Finished"),
    ]

    for season, round_no, code, team, circuit, finish, quali, status in results:
        rows.append({
            "Season": season,
            "Round": round_no,
            "DriverCode": code,
            "Driver": code,
            "Team": team,
            "CircuitId": circuit,
            "FinishPosition": finish,
            "QualifyingPosition": quali,
            "Status": status,
        })

    return pd.DataFrame(rows)


def test_feature_lists_are_available():
    assert "DriverFormQuali" in FORM_FEATURES_V2
    assert "TeamFormQuali" in FORM_FEATURES_V2
    assert "TeamDnfRate" in FORM_FEATURES_V2
    assert "CircuitTeamForm" in FORM_FEATURES_V2
    assert "DriverCircuitQuali" in FORM_FEATURES_V2
    assert "QualifyingPosition" in GRID_FEATURES_V2


def test_v2_features_are_created():
    result = add_form_features_v2(sample_history())

    for feature in FORM_FEATURES_V2:
        assert feature in result.columns


def test_features_do_not_contain_missing_values():
    result = add_form_features_v2(sample_history())

    for feature in FORM_FEATURES_V2:
        assert result[feature].notna().all(), feature


def test_driver_form_uses_previous_races_only():
    history = sample_history()
    result = add_form_features_v2(history)

    driver = result[
        (result["DriverCode"] == "VER")
        & (result["Round"] == 2)
    ].iloc[0]

    assert driver["DriverFormFinish"] == pytest.approx(1.0)
    assert driver["DriverFormQuali"] == pytest.approx(2.0)


def test_current_race_results_do_not_change_own_features():
    history = sample_history()

    original = add_form_features_v2(history)

    changed = history.copy()
    mask = (
        (changed["Season"] == 2018)
        & (changed["Round"] == 2)
        & (changed["DriverCode"] == "VER")
    )

    changed.loc[mask, "FinishPosition"] = 20
    changed.loc[mask, "QualifyingPosition"] = 20
    changed.loc[mask, "Status"] = "Collision"

    modified = add_form_features_v2(changed)

    original_row = original.loc[mask].iloc[0]
    modified_row = modified.loc[mask].iloc[0]

    for feature in FORM_FEATURES_V2:
        assert original_row[feature] == pytest.approx(
            modified_row[feature]
        )


def test_team_features_use_previous_team_races_only():
    history = sample_history()
    original = add_form_features_v2(history)

    changed = history.copy()
    mask = (
        (changed["Season"] == 2018)
        & (changed["Round"] == 2)
        & (changed["Team"] == "Red Bull")
    )

    changed.loc[mask, "FinishPosition"] = 20
    changed.loc[mask, "QualifyingPosition"] = 20
    changed.loc[mask, "Status"] = "Collision"

    modified = add_form_features_v2(changed)

    original_rows = original.loc[mask].sort_values("DriverCode")
    modified_rows = modified.loc[mask].sort_values("DriverCode")

    for feature in [
        "TeamFormFinish",
        "TeamFormQuali",
        "TeamDnfRate",
        "CircuitTeamForm",
    ]:
        assert np.allclose(
            original_rows[feature].to_numpy(),
            modified_rows[feature].to_numpy(),
        )


def test_future_race_features_accept_explicit_roster():
    history = sample_history()

    roster = pd.DataFrame([
        {
            "DriverCode": "VER",
            "Driver": "Max Verstappen",
            "Team": "Red Bull",
        },
        {
            "DriverCode": "HAM",
            "Driver": "Lewis Hamilton",
            "Team": "Mercedes",
        },
    ])

    result = next_race_features_v2(
        history,
        season=2018,
        round_no=4,
        roster=roster,
        circuit_id="monaco",
    )

    assert len(result) == 2
    assert result["QualifyingPosition"].isna().all()

    for feature in FORM_FEATURES_V2:
        assert result[feature].notna().all()


def test_grid_features_accept_qualifying_results():
    history = sample_history()

    qualifying = pd.DataFrame([
        {
            "DriverCode": "VER",
            "Driver": "Max Verstappen",
            "Team": "Red Bull",
            "QualifyingPosition": 1,
        },
        {
            "DriverCode": "HAM",
            "Driver": "Lewis Hamilton",
            "Team": "Mercedes",
            "QualifyingPosition": 2,
        },
    ])

    result = grid_race_features_v2(
        history,
        season=2018,
        round_no=4,
        qualifying=qualifying,
        circuit_id="silverstone",
    )

    assert len(result) == 2
    assert result["QualifyingPosition"].tolist() == [1, 2]


def test_missing_required_history_column_raises_error():
    history = sample_history().drop(columns=["CircuitId"])

    with pytest.raises(ValueError, match="CircuitId"):
        add_form_features_v2(history)


def test_missing_roster_column_raises_error():
    history = sample_history()

    roster = pd.DataFrame([
        {"DriverCode": "VER"}
    ])

    with pytest.raises(ValueError, match="Team"):
        next_race_features_v2(
            history,
            season=2018,
            round_no=4,
            roster=roster,
        )
