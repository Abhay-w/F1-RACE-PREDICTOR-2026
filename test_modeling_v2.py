import numpy as np
import pandas as pd
import pytest

import modeling_v2 as mv2


def sample_frame():
    rows = []

    drivers = [
        ("VER", "Red Bull"),
        ("HAM", "Mercedes"),
        ("LEC", "Ferrari"),
        ("NOR", "McLaren"),
    ]

    for season in range(2018, 2026):
        for round_no in range(1, 4):
            for position, (driver, team) in enumerate(drivers, start=1):
                rows.append({
                    "Season": season,
                    "Round": round_no,
                    "DriverCode": driver,
                    "Team": team,
                    "FinishPosition": position,
                    "QualifyingPosition": position,
                    "DriverFormFinish": position + 0.2,
                    "TeamFormFinish": position + 0.3,
                    "CircuitFormFinish": position + 0.4,
                    "DriverDnfRate": 0.05,
                    "DriverFormQuali": position + 0.1,
                    "TeamFormQuali": position + 0.2,
                    "DriverFinishTrend": 0.0,
                    "TeamDnfRate": 0.05,
                    "CircuitTeamForm": position + 0.5,
                    "DriverCircuitQuali": position + 0.1,
                })

    return pd.DataFrame(rows)


def test_model_configurations_exist():
    assert "form" in mv2.CONFIGS
    assert "grid" in mv2.CONFIGS

    assert "DriverFormFinish" in mv2.CONFIGS["form"]["features"]
    assert "QualifyingPosition" in mv2.CONFIGS["grid"]["features"]


def test_four_model_candidates_are_available():
    candidates = mv2.make_candidates()

    assert len(candidates) == 4
    assert "Gradient Boosting" in candidates
    assert "Random Forest" in candidates
    assert "Extra Trees" in candidates
    assert "Hist Gradient Boosting" in candidates


def test_model_pipeline_can_fit_and_predict():
    candidates = mv2.make_candidates()
    estimator = candidates["Gradient Boosting"]

    model = mv2.make_pipeline(estimator)

    X = pd.DataFrame({
        "feature_a": [1, 2, 3, 4, 5],
        "feature_b": [5, 4, 3, 2, 1],
    })

    y = np.array([1, 2, 3, 4, 5])

    model.fit(X, y)
    predictions = model.predict(X)

    assert len(predictions) == 5
    assert np.isfinite(predictions).all()


def test_prepare_xy_returns_expected_data():
    frame = sample_frame()
    features = mv2.CONFIGS["form"]["features"]

    X, y = mv2.prepare_xy(frame, features)

    assert len(X) == len(frame)
    assert len(y) == len(frame)
    assert list(X.columns) == features


def test_prepare_xy_raises_for_missing_feature():
    frame = sample_frame()

    with pytest.raises(ValueError, match="Missing model features"):
        mv2.prepare_xy(frame, ["feature_that_does_not_exist"])


def test_race_metrics_return_expected_fields():
    frame = pd.DataFrame({
        "Season": [2025, 2025, 2025, 2025],
        "Round": [1, 1, 1, 1],
        "DriverCode": ["VER", "HAM", "LEC", "NOR"],
        "FinishPosition": [1, 2, 3, 4],
    })

    predictions = [1.0, 2.0, 3.0, 4.0]

    metrics = mv2.calculate_race_metrics(frame, predictions)

    assert metrics["races"] == 1
    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["winner_accuracy"] == pytest.approx(1.0)
    assert metrics["top3_hit_rate"] == pytest.approx(1.0)
    assert metrics["spearman"] == pytest.approx(1.0)


def test_race_metrics_reject_empty_data():
    frame = pd.DataFrame({
        "Season": [],
        "Round": [],
        "DriverCode": [],
        "FinishPosition": [],
    })

    with pytest.raises(ValueError, match="No valid race metrics"):
        mv2.calculate_race_metrics(frame, [])


def test_race_metrics_reject_prediction_length_mismatch():
    frame = pd.DataFrame({
        "Season": [2025, 2025],
        "Round": [1, 1],
        "DriverCode": ["VER", "HAM"],
        "FinishPosition": [1, 2],
    })

    with pytest.raises(ValueError, match="Prediction length"):
        mv2.calculate_race_metrics(frame, [1.0])


def test_walk_forward_validation_runs():
    frame = sample_frame()

    estimator = mv2.make_candidates()["Gradient Boosting"]

    result = mv2.walk_forward_validate(
        frame,
        config_name="form",
        model_name="Gradient Boosting",
        estimator=estimator,
    )

    assert result["model_name"] == "Gradient Boosting"
    assert result["model"]["mae"] >= 0
    assert result["baseline"]["mae"] >= 0
    assert len(result["seasons"]) == len(mv2.TEST_SEASONS)


def test_walk_forward_uses_same_records_for_model_and_baseline():
    frame = sample_frame()

    # Remove one baseline value from the 2021 test season.
    # The model and baseline should both be evaluated on the same
    # remaining records for that season.
    mask = (
        (frame["Season"] == 2021)
        & (frame["Round"] == 1)
        & (frame["DriverCode"] == "VER")
    )

    frame.loc[mask, "DriverFormFinish"] = np.nan

    estimator = mv2.make_candidates()["Gradient Boosting"]

    result = mv2.walk_forward_validate(
        frame,
        config_name="form",
        model_name="Gradient Boosting",
        estimator=estimator,
    )

    records_by_season = {
        item["season"]: item["testing_records"]
        for item in result["seasons"]
    }

    assert records_by_season[2021] == 11

    for season in [2022, 2023, 2024, 2025]:
        assert records_by_season[season] == 12


def test_final_model_is_saved(tmp_path, monkeypatch):
    frame = sample_frame()

    monkeypatch.setattr(mv2, "OUTPUT_DIR", tmp_path)

    estimator = mv2.make_candidates()["Gradient Boosting"]

    model = mv2.train_final_model(
        frame,
        config_name="form",
        model_name="Gradient Boosting",
        estimator=estimator,
    )

    expected_file = tmp_path / "v2_form_model.joblib"

    assert expected_file.exists()
    assert model is not None


def test_training_period_configuration():
    assert mv2.START_YEAR == 2018
    assert mv2.FINAL_TRAIN_THROUGH == 2025
    assert mv2.TEST_SEASONS == [2021, 2022, 2023, 2024, 2025]
