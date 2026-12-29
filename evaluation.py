
import numpy as np
import pandas as pd

RACE_KEYS = ["Season", "Round"]
RACE_METRICS = ["winner_hit", "top3_hit", "spearman", "rank_mae"]

def _spearman(a, b):
    """Calculate Spearman rank correlation safely."""
    a = pd.to_numeric(pd.Series(a), errors="coerce")
    b = pd.to_numeric(pd.Series(b), errors="coerce")

    valid = a.notna() & b.notna()
    a = a[valid].rank().to_numpy(dtype=float)
    b = b[valid].rank().to_numpy(dtype=float)

    if len(a) < 2:
        return float("nan")

    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")

    return float(np.corrcoef(a, b)[0, 1])

def per_race_metrics(df, score_col):
    """
    Evaluate predicted finishing order for each race.

    Lower score_col values indicate better predicted positions.
    """
    required = RACE_KEYS + ["FinishPosition", score_col]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df.empty:
        return pd.DataFrame(columns=RACE_KEYS + RACE_METRICS)

    data = df.copy()

    data["FinishPosition"] = pd.to_numeric(
        data["FinishPosition"], errors="coerce"
    )
    data[score_col] = pd.to_numeric(
        data[score_col], errors="coerce"
    )

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(
        subset=RACE_KEYS + ["FinishPosition", score_col]
    )

    rows = []

    for (season, rnd), race in data.groupby(
        RACE_KEYS, sort=True
    ):
        if len(race) < 3:
            continue

        sort_cols = [score_col]

        if "DriverCode" in race.columns:
            sort_cols.append("DriverCode")

        race = race.sort_values(
            sort_cols, kind="stable"
        ).reset_index(drop=True)

        actual = race["FinishPosition"].to_numpy(dtype=float)

        predicted_top3 = actual[:3]
        actual_top3_count = min(
            3, int(np.sum(actual <= 3))
        )

        top3_hits = int(np.sum(predicted_top3 <= 3))

        top3_hit = (
            top3_hits / actual_top3_count
            if actual_top3_count > 0
            else float("nan")
        )

        predicted_rank = np.arange(1, len(race) + 1)

        rows.append({
            "Season": season,
            "Round": rnd,
            "winner_hit": float(actual[0] == 1),
            "top3_hit": float(top3_hit),
            "spearman": _spearman(
                predicted_rank, actual
            ),
            "rank_mae": float(
                np.mean(np.abs(predicted_rank - actual))
            ),
        })

    return pd.DataFrame(
        rows, columns=RACE_KEYS + RACE_METRICS
    )

def summarize(per_race):
    """Summarize race-level metrics safely."""
    if per_race.empty:
        return {
            "races": 0,
            "winner_accuracy": float("nan"),
            "top3_hit_rate": float("nan"),
            "spearman": float("nan"),
            "rank_mae": float("nan"),
        }

    return {
        "races": int(len(per_race)),
        "winner_accuracy": float(
            per_race["winner_hit"].mean()
        ),
        "top3_hit_rate": float(
            per_race["top3_hit"].mean()
        ),
        "spearman": float(
            per_race["spearman"].mean()
        ),
        "rank_mae": float(
            per_race["rank_mae"].mean()
        ),
    }

def paired_difference(
    model_races,
    base_races,
    metric,
    n_bootstrap=10000,
    random_state=42,
):
    """
    Calculate paired model-minus-baseline difference.

    Confidence intervals use bootstrap resampling of races,
    preserving the pairing between model and baseline.
    """
    required = RACE_KEYS + [metric]

    for name, frame in (
        ("model_races", model_races),
        ("base_races", base_races),
    ):
        missing = [
            col for col in required if col not in frame.columns
        ]
        if missing:
            raise ValueError(
                f"{name} is missing columns: {missing}"
            )

        if frame.duplicated(RACE_KEYS).any():
            raise ValueError(
                f"{name} contains duplicate season/round rows."
            )

    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least 1.")

    merged = model_races[required].merge(
        base_races[required],
        on=RACE_KEYS,
        how="inner",
        suffixes=("_model", "_baseline"),
        validate="one_to_one",
    )

    differences = (
        merged[f"{metric}_model"]
        - merged[f"{metric}_baseline"]
    ).replace([np.inf, -np.inf], np.nan).dropna()

    n = len(differences)

    if n < 2:
        return {
            "mean": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "n": n,
        }

    values = differences.to_numpy(dtype=float)
    mean_difference = float(np.mean(values))

    rng = np.random.default_rng(random_state)
    bootstrap_means = np.empty(n_bootstrap)

    for i in range(n_bootstrap):
        sample = rng.choice(values, size=n, replace=True)
        bootstrap_means[i] = np.mean(sample)

    low, high = np.quantile(
        bootstrap_means, [0.025, 0.975]
    )

    return {
        "mean": mean_difference,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n": int(n),
    }
