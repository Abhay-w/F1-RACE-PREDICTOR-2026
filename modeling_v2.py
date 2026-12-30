import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from form_features_v2 import (
    FORM_FEATURES_V2,
    GRID_FEATURES_V2,
    add_form_features_v2,
)
from jolpica_data import fetch_race_training_data


# ============================================================
# F1 RACE PREDICTOR — V2 MODEL TRAINING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "v2_results"

START_YEAR = 2018
FINAL_TRAIN_THROUGH = 2025
TEST_SEASONS = [2021, 2022, 2023, 2024, 2025]

TARGET = "FinishPosition"
RACE_KEYS = ["Season", "Round"]

RANDOM_STATE = 42

CONFIGS = {
    "form": {
        "features": FORM_FEATURES_V2,
        "baseline": "DriverFormFinish",
        "label": "Form only (before qualifying)",
        "model_file": "v2_form_model.joblib",
    },
    "grid": {
        "features": GRID_FEATURES_V2,
        "baseline": "QualifyingPosition",
        "label": "Grid + form (after qualifying)",
        "model_file": "v2_grid_model.joblib",
    },
}


# ============================================================
# MODEL CANDIDATES
# ============================================================

def make_candidates():
    return {
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.04,
            max_depth=2,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }


def make_pipeline(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", estimator),
    ])


def clone_estimator(estimator):
    """Create a fresh estimator with the same hyperparameters."""
    return estimator.__class__(**estimator.get_params())


# ============================================================
# DATA PREPARATION
# ============================================================

def load_v2_frame(refresh=False):
    print("Loading historical F1 data...")

    raw = fetch_race_training_data(
        start_year=START_YEAR,
        end_year=FINAL_TRAIN_THROUGH,
        refresh=refresh,
        require_qualifying=True,
    )

    if raw.empty:
        raise ValueError("Historical training dataset is empty.")

    print(f"Loaded {len(raw)} driver-race records.")

    frame = add_form_features_v2(raw)

    for column in ["Season", "Round", TARGET]:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    frame = frame.dropna(
        subset=["Season", "Round", TARGET]
    ).copy()

    frame["Season"] = frame["Season"].astype(int)
    frame["Round"] = frame["Round"].astype(int)

    frame = frame.sort_values(
        ["Season", "Round", "DriverCode"],
        kind="stable",
    ).reset_index(drop=True)

    return frame


def prepare_xy(frame, features):
    missing = [
        column for column in features
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            "Missing model features: " + ", ".join(missing)
        )

    X = frame[features].apply(
        pd.to_numeric,
        errors="coerce",
    )

    y = pd.to_numeric(
        frame[TARGET],
        errors="coerce",
    )

    valid = y.notna()

    return X.loc[valid], y.loc[valid]


# ============================================================
# RACE-LEVEL EVALUATION
# ============================================================

def calculate_race_metrics(frame, predictions):
    if len(frame) != len(predictions):
        raise ValueError(
            "Prediction count must match the number of frame rows."
        )

    data = frame[
        RACE_KEYS + ["DriverCode", TARGET]
    ].copy()

    data["Prediction"] = np.asarray(predictions)

    race_results = []

    for (season, round_no), race in data.groupby(
        RACE_KEYS,
        sort=True,
    ):
        race = race.dropna(
            subset=[TARGET, "Prediction"]
        ).copy()

        if len(race) < 2:
            continue

        actual = race[TARGET].to_numpy(dtype=float)
        predicted = race["Prediction"].to_numpy(dtype=float)

        actual_order = np.argsort(
            actual,
            kind="stable",
        )

        predicted_order = np.lexsort((
            race["DriverCode"].astype(str).to_numpy(),
            predicted,
        ))

        actual_top3 = set(
            race.iloc[actual_order[:3]]["DriverCode"]
        )

        predicted_top3 = set(
            race.iloc[predicted_order[:3]]["DriverCode"]
        )

        actual_winner = race.iloc[
            actual_order[0]
        ]["DriverCode"]

        predicted_winner = race.iloc[
            predicted_order[0]
        ]["DriverCode"]

        actual_ranks = race[TARGET].rank(
            method="average"
        )

        predicted_ranks = race["Prediction"].rank(
            method="average"
        )

        correlation = actual_ranks.corr(
            predicted_ranks,
            method="spearman",
        )

        race_results.append({
            "Season": int(season),
            "Round": int(round_no),
            "WinnerHit": float(
                actual_winner == predicted_winner
            ),
            "Top3Hit": len(
                actual_top3.intersection(predicted_top3)
            ) / min(3, len(race)),
            "Spearman": (
                float(correlation)
                if pd.notna(correlation)
                else 0.0
            ),
            "RankMAE": float(
                np.mean(
                    np.abs(
                        actual_ranks.to_numpy()
                        - predicted_ranks.to_numpy()
                    )
                )
            ),
            "MAE": float(
                np.mean(
                    np.abs(actual - predicted)
                )
            ),
        })

    if not race_results:
        raise ValueError(
            "No valid race metrics could be calculated."
        )

    results = pd.DataFrame(race_results)

    return {
        "races": int(len(results)),
        "mae": float(results["MAE"].mean()),
        "winner_accuracy": float(results["WinnerHit"].mean()),
        "top3_hit_rate": float(results["Top3Hit"].mean()),
        "spearman": float(results["Spearman"].mean()),
        "rank_mae": float(results["RankMAE"].mean()),
        "per_race": results.to_dict(orient="records"),
    }


# ============================================================
# WALK-FORWARD VALIDATION
# ============================================================

def walk_forward_validate(
    frame,
    config_name,
    model_name,
    estimator,
):
    config = CONFIGS[config_name]
    features = config["features"]
    baseline_column = config["baseline"]

    season_results = []

    print(
        f"\nValidating {config['label']} "
        f"with {model_name}"
    )

    for test_season in TEST_SEASONS:
        train = frame[
            frame["Season"] < test_season
        ].copy()

        test = frame[
            frame["Season"] == test_season
        ].copy()

        if train.empty or test.empty:
            warnings.warn(
                f"Skipping {test_season}: missing training or test data."
            )
            continue

        X_train, y_train = prepare_xy(
            train,
            features,
        )

        X_test, y_test = prepare_xy(
            test,
            features,
        )

        if X_train.empty or X_test.empty:
            warnings.warn(
                f"Skipping {test_season}: no usable feature rows."
            )
            continue

        # Fair comparison: model and baseline use exactly
        # the same test records.
        baseline_values = pd.to_numeric(
            test.loc[X_test.index, baseline_column],
            errors="coerce",
        )

        baseline_valid = baseline_values.notna()

        common_index = X_test.index[baseline_valid]

        if len(common_index) == 0:
            warnings.warn(
                f"Skipping {test_season}: no common model/baseline records."
            )
            continue

        model = make_pipeline(
            clone_estimator(estimator)
        )

        model.fit(
            X_train,
            y_train,
        )

        common_X_test = X_test.loc[common_index]

        predictions = model.predict(
            common_X_test
        )

        common_test = test.loc[common_index].copy()

        common_y_test = y_test.loc[common_index]

        common_test[TARGET] = common_y_test

        baseline_predictions = baseline_values.loc[
            common_index
        ].to_numpy(dtype=float)

        model_metrics = calculate_race_metrics(
            common_test,
            predictions,
        )

        baseline_metrics = calculate_race_metrics(
            common_test,
            baseline_predictions,
        )

        season_results.append({
            "season": int(test_season),
            "training_records": int(len(X_train)),
            "testing_records": int(len(common_index)),
            "model": {
                key: value
                for key, value in model_metrics.items()
                if key != "per_race"
            },
            "baseline": {
                key: value
                for key, value in baseline_metrics.items()
                if key != "per_race"
            },
        })

        print(
            f"  {test_season}: "
            f"Model MAE={model_metrics['mae']:.3f}, "
            f"Baseline MAE={baseline_metrics['mae']:.3f}, "
            f"Common records={len(common_index)}"
        )

    if not season_results:
        raise ValueError(
            f"No validation results for {config_name} / {model_name}."
        )

    metrics = [
        "mae",
        "winner_accuracy",
        "top3_hit_rate",
        "spearman",
        "rank_mae",
    ]

    model_aggregate = {
        metric: float(
            np.mean([
                result["model"][metric]
                for result in season_results
            ])
        )
        for metric in metrics
    }

    baseline_aggregate = {
        metric: float(
            np.mean([
                result["baseline"][metric]
                for result in season_results
            ])
        )
        for metric in metrics
    }

    return {
        "model_name": model_name,
        "model": model_aggregate,
        "baseline": baseline_aggregate,
        "seasons": season_results,
    }


# ============================================================
# FINAL MODEL TRAINING
# ============================================================

def train_final_model(
    frame,
    config_name,
    model_name,
    estimator,
):
    config = CONFIGS[config_name]
    features = config["features"]

    training = frame[
        frame["Season"] <= FINAL_TRAIN_THROUGH
    ].copy()

    X, y = prepare_xy(
        training,
        features,
    )

    if X.empty:
        raise ValueError(
            f"No training records for {config_name}."
        )

    model = make_pipeline(
        clone_estimator(estimator)
    )

    model.fit(
        X,
        y,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = OUTPUT_DIR / config["model_file"]

    joblib.dump(
        {
            "model": model,
            "features": features,
            "model_name": model_name,
            "variant": config["label"],
            "training_through": FINAL_TRAIN_THROUGH,
        },
        output_path,
    )

    print(f"Saved model: {output_path}")

    return model


# ============================================================
# RUN MODEL COMPARISON
# ============================================================

def train_and_compare(refresh=False):
    frame = load_v2_frame(
        refresh=refresh
    )

    report = {
        "project": "F1 Race Predictor V2",
        "training_period": (
            f"{START_YEAR}-{FINAL_TRAIN_THROUGH}"
        ),
        "validation_seasons": TEST_SEASONS,
        "validation_method": (
            "Expanding-window walk-forward"
        ),
        "target": TARGET,
        "results": {},
    }

    candidates = make_candidates()

    for config_name in CONFIGS:
        print("\n" + "=" * 65)
        print(CONFIGS[config_name]["label"])
        print("=" * 65)

        comparisons = []

        for model_name, estimator in candidates.items():
            result = walk_forward_validate(
                frame,
                config_name,
                model_name,
                estimator,
            )

            comparisons.append(result)

        comparisons.sort(
            key=lambda item: item["model"]["mae"]
        )

        report["results"][config_name] = {
            "label": CONFIGS[config_name]["label"],
            "features": CONFIGS[config_name]["features"],
            "baseline": CONFIGS[config_name]["baseline"],
            "candidates": comparisons,
            "selected_model": comparisons[0]["model_name"],
            "selection_metric": (
                "Lowest mean walk-forward MAE"
            ),
        }

        selected_name = comparisons[0]["model_name"]
        selected_estimator = candidates[selected_name]

        print(
            f"\nSelected {config_name} model: "
            f"{selected_name}"
        )

        train_final_model(
            frame,
            config_name,
            selected_name,
            selected_estimator,
        )

    report_path = OUTPUT_DIR / "v2_model_comparison.json"

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    print("\n" + "=" * 65)
    print("V2 MODEL TRAINING COMPLETE")
    print("=" * 65)
    print(f"Comparison report: {report_path}")

    return report


if __name__ == "__main__":
    import sys

    refresh = "--refresh" in sys.argv

    train_and_compare(
        refresh=refresh
    )
