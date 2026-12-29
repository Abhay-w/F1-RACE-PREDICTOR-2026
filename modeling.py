import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from evaluation import (
    paired_difference,
    per_race_metrics,
    summarize,
)
from form_features import (
    FORM_FEATURES,
    GRID_FEATURES,
    add_form_features,
)
from jolpica_data import fetch_race_training_data


PROJECT_DIR = Path(__file__).resolve().parent

TARGET = "FinishPosition"

TRAIN_START = 2018
TEST_SEASONS = [2021, 2022, 2023, 2024, 2025]

# Keep final production training within verified historical data.
FINAL_TRAIN_THROUGH = 2025

MODEL_PARAMS = dict(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=2,
    random_state=42,
)

CONFIGS = {
    "grid": {
        "features": GRID_FEATURES,
        "model": "position_model.joblib",
        "metrics": "model_metrics.json",
        "label": "Grid + form (after qualifying)",
        "baseline": "QualifyingPosition",
        "baseline_name": "grid_order",
    },

    "form": {
        "features": FORM_FEATURES,
        "model": "form_model.joblib",
        "metrics": "form_metrics.json",
        "label": "Form only (before qualifying)",
        "baseline": "DriverFormFinish",
        "baseline_name": "driver_form_order",
    },
}


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

def load_frame(refresh=False, end_year=FINAL_TRAIN_THROUGH):

    history = fetch_race_training_data(
        TRAIN_START,
        end_year,
        refresh,
    )

    if history.empty:
        raise ValueError("No historical race data available.")

    history = history.sort_values(
        ["Season", "Round", "DriverCode"],
        kind="stable",
    ).reset_index(drop=True)

    races = history.groupby("Season")["Round"].nunique()

    print("\nRaces per season:")
    print(races.to_string())

    frame = add_form_features(history)

    frame = frame[
        frame["Season"] >= TRAIN_START
    ].copy()

    return frame


# --------------------------------------------------
# METRIC HELPERS
# --------------------------------------------------

def calculate_mae(actual, predicted):

    actual = pd.to_numeric(
        actual, errors="coerce"
    )

    predicted = pd.to_numeric(
        predicted, errors="coerce"
    )

    valid = actual.notna() & predicted.notna()

    if not valid.any():
        return float("nan")

    return float(
        np.mean(
            np.abs(
                actual[valid] - predicted[valid]
            )
        )
    )


def evaluate_race_scores(test, score_col):

    return per_race_metrics(
        test,
        score_col,
    )


# --------------------------------------------------
# WALK-FORWARD VALIDATION
# --------------------------------------------------

def walk_forward_validation(frame, kind):

    cfg = CONFIGS[kind]

    features = cfg["features"]

    baseline_col = cfg["baseline"]

    baseline_name = cfg["baseline_name"]

    results = []

    all_model_races = []
    all_baseline_races = []

    print("\n====================================")
    print("WALK-FORWARD VALIDATION")
    print(cfg["label"])
    print("====================================")

    for test_season in TEST_SEASONS:

        train = frame[
            frame["Season"] < test_season
        ].copy()

        test = frame[
            frame["Season"] == test_season
        ].copy()

        train = train.dropna(
            subset=features + [TARGET]
        )

        test = test.dropna(
            subset=features + [TARGET, baseline_col]
        )

        if train.empty or test.empty:

            print(
                f"Skipping {test_season}: "
                "insufficient training or testing data."
            )

            continue

        print(
            f"\nTraining: {TRAIN_START}-{test_season - 1}"
        )

        print(
            f"Testing: {test_season}"
        )

        model = GradientBoostingRegressor(
            **MODEL_PARAMS
        )

        model.fit(
            train[features],
            train[TARGET],
        )

        test["ModelScore"] = model.predict(
            test[features]
        )

        test["BaselineScore"] = test[baseline_col]

        model_races = evaluate_race_scores(
            test,
            "ModelScore",
        )

        baseline_races = evaluate_race_scores(
            test,
            "BaselineScore",
        )

        model_summary = summarize(model_races)

        baseline_summary = summarize(baseline_races)

        model_mae = calculate_mae(
            test[TARGET],
            test["ModelScore"],
        )

        baseline_mae = calculate_mae(
            test[TARGET],
            test["BaselineScore"],
        )

        paired = {
            metric: paired_difference(
                model_races,
                baseline_races,
                metric,
            )
            for metric in [
                "winner_hit",
                "top3_hit",
                "spearman",
            ]
        }

        season_result = {
            "season": int(test_season),

            "training_period": (
                f"{TRAIN_START}-{test_season - 1}"
            ),

            "testing_period": str(test_season),

            "training_records": int(len(train)),

            "testing_records": int(len(test)),

            "model_mae": model_mae,

            "baseline_mae": baseline_mae,

            "relative_improvement_percent": (
                (baseline_mae - model_mae)
                / baseline_mae * 100
                if baseline_mae > 0
                else float("nan")
            ),

            "model_metrics": model_summary,

            "baseline_metrics": baseline_summary,

            "paired_difference": paired,
        }

        results.append(season_result)

        model_races["Season"] = test_season
        baseline_races["Season"] = test_season

        all_model_races.append(model_races)
        all_baseline_races.append(baseline_races)

        print(
            f"Model MAE: {model_mae:.3f}"
        )

        print(
            f"Baseline MAE: {baseline_mae:.3f}"
        )

        print(
            f"Model winner accuracy: "
            f"{model_summary['winner_accuracy']:.3f}"
        )

        print(
            f"Model Top-3 accuracy: "
            f"{model_summary['top3_hit_rate']:.3f}"
        )

        print(
            f"Model Spearman: "
            f"{model_summary['spearman']:.3f}"
        )

    if not results:

        raise ValueError(
            "Walk-forward validation produced no results."
        )

    model_races = pd.concat(
        all_model_races,
        ignore_index=True,
    )

    baseline_races = pd.concat(
        all_baseline_races,
        ignore_index=True,
    )

    overall_model = summarize(model_races)

    overall_baseline = summarize(baseline_races)

    overall_paired = {
        metric: paired_difference(
            model_races,
            baseline_races,
            metric,
        )
        for metric in [
            "winner_hit",
            "top3_hit",
            "spearman",
        ]
    }

    all_model_mae = np.mean([
        item["model_mae"]
        for item in results
    ])

    all_baseline_mae = np.mean([
        item["baseline_mae"]
        for item in results
    ])

    return {
        "seasons_evaluated": [
            item["season"] for item in results
        ],

        "season_results": results,

        "overall_model_metrics": overall_model,

        "overall_baseline_metrics": overall_baseline,

        "overall_model_mae": float(all_model_mae),

        "overall_baseline_mae": float(all_baseline_mae),

        "overall_relative_improvement_percent": (
            float(
                (all_baseline_mae - all_model_mae)
                / all_baseline_mae * 100
            )
            if all_baseline_mae > 0
            else float("nan")
        ),

        "overall_paired_difference": overall_paired,

        "baseline": baseline_col,

        "baseline_name": baseline_name,
    }


# --------------------------------------------------
# FINAL MODEL TRAINING
# --------------------------------------------------

def train_final_model(frame, kind):

    cfg = CONFIGS[kind]

    features = cfg["features"]

    final_data = frame[
        frame["Season"] <= FINAL_TRAIN_THROUGH
    ].dropna(
        subset=features + [TARGET]
    ).copy()

    if final_data.empty:

        raise ValueError(
            "No data available for final model training."
        )

    model = GradientBoostingRegressor(
        **MODEL_PARAMS
    )

    model.fit(
        final_data[features],
        final_data[TARGET],
    )

    model_path = PROJECT_DIR / cfg["model"]

    joblib.dump(
        model,
        model_path,
    )

    print(
        f"\nFinal model saved: {cfg['model']}"
    )

    return model, final_data


# --------------------------------------------------
# MAIN TRAINING FUNCTION
# --------------------------------------------------

def train_and_evaluate(kind, refresh=False):

    if kind not in CONFIGS:

        raise ValueError(
            f"Unknown model type: {kind}"
        )

    cfg = CONFIGS[kind]

    print("\n====================================")
    print(cfg["label"])
    print("====================================")

    frame = load_frame(
        refresh=refresh,
        end_year=FINAL_TRAIN_THROUGH,
    )

    frame = frame.dropna(
        subset=cfg["features"] + [TARGET]
    )

    # Historical evaluation
    validation = walk_forward_validation(
        frame,
        kind,
    )

    # Final production model
    final_model, final_data = train_final_model(
        frame,
        kind,
    )

    metrics = {

        "model": "Gradient Boosting Regressor",

        "variant": cfg["label"],

        "features": cfg["features"],

        "target": TARGET,

        "validation_method": (
            "Expanding-window walk-forward validation"
        ),

        "validation": validation,

        "final_model_training_period": (
            f"{int(final_data['Season'].min())}-"
            f"{int(final_data['Season'].max())}"
        ),

        "final_model_training_records": int(
            len(final_data)
        ),

        "model_params": MODEL_PARAMS,

        "baseline": cfg["baseline"],

    }

    metrics_path = PROJECT_DIR / cfg["metrics"]

    with open(
        metrics_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=2,
            allow_nan=True,
        )

    print("\n====================================")
    print("VALIDATION SUMMARY")
    print("====================================")

    print(
        pd.DataFrame(
            validation["season_results"]
        )[
            [
                "season",
                "model_mae",
                "baseline_mae",
                "relative_improvement_percent",
            ]
        ].round(3).to_string(index=False)
    )

    print(
        f"\nOverall model MAE: "
        f"{validation['overall_model_mae']:.3f}"
    )

    print(
        f"Overall baseline MAE: "
        f"{validation['overall_baseline_mae']:.3f}"
    )

    print(
        f"Overall improvement: "
        f"{validation['overall_relative_improvement_percent']:.2f}%"
    )

    print(
        f"\nMetrics saved: {cfg['metrics']}"
    )

    return metrics
