
import numpy as np
import pandas as pd
import pytest

from evaluation import (
    _spearman,
    per_race_metrics,
    summarize,
    paired_difference,
)

def test_spearman():
    assert _spearman([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)

def test_spearman_negative():
    assert _spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)

def test_spearman_missing_values():
    assert _spearman([1, 2, np.nan], [1, 2, 3]) == pytest.approx(1.0)

def test_spearman_constant_values():
    assert np.isnan(_spearman([1, 1, 1], [1, 2, 3]))

def test_per_race_metrics():
    df = pd.DataFrame({
        "Season": [2025] * 4,
        "Round": [1] * 4,
        "DriverCode": ["AAA", "BBB", "CCC", "DDD"],
        "FinishPosition": [2, 1, 3, 4],
        "PredictionScore": [1, 2, 3, 4],
    })

    result = per_race_metrics(df, "PredictionScore")

    assert len(result) == 1
    assert result.iloc[0]["winner_hit"] == 0
    assert result.iloc[0]["top3_hit"] == pytest.approx(1.0)
    assert result.iloc[0]["spearman"] == pytest.approx(0.8)
    assert result.iloc[0]["rank_mae"] == pytest.approx(0.5)

def test_empty_data():
    df = pd.DataFrame(
        columns=["Season", "Round", "FinishPosition", "PredictionScore"]
    )
    assert per_race_metrics(df, "PredictionScore").empty

def test_summarize():
    df = pd.DataFrame({
        "winner_hit": [1, 0],
        "top3_hit": [1.0, 0.5],
        "spearman": [0.9, 0.7],
        "rank_mae": [1.0, 2.0],
    })

    summary = summarize(df)
    assert summary["races"] == 2
    assert summary["winner_accuracy"] == 0.5

def test_paired_difference():
    model = pd.DataFrame({
        "Season": [2025, 2025],
        "Round": [1, 2],
        "spearman": [0.8, 0.6],
    })

    baseline = pd.DataFrame({
        "Season": [2025, 2025],
        "Round": [1, 2],
        "spearman": [0.6, 0.5],
    })

    result = paired_difference(
        model, baseline, "spearman", n_bootstrap=1000
    )

    assert result["n"] == 2
    assert result["mean"] == pytest.approx(0.15)
