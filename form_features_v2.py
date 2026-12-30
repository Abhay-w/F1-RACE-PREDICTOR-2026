import numpy as np
import pandas as pd

# ============================================================
# F1 RACE PREDICTOR — V2 FEATURE ENGINEERING
# All historical features use previous races only.
# ============================================================

DRIVER_WINDOW = 5
TEAM_WINDOW = 5
DNF_WINDOW = 10
TREND_SHORT_WINDOW = 3
TREND_LONG_WINDOW = 5

DEFAULT_FINISH = 10.5
DEFAULT_DNF = 0.10
DEFAULT_QUALI = 10.5

FORM_FEATURES_V2 = [
    "DriverFormFinish",
    "TeamFormFinish",
    "CircuitFormFinish",
    "DriverDnfRate",
    "DriverFormQuali",
    "TeamFormQuali",
    "DriverFinishTrend",
    "TeamDnfRate",
    "CircuitTeamForm",
    "DriverCircuitQuali",
]

GRID_FEATURES_V2 = ["QualifyingPosition"] + FORM_FEATURES_V2

REQUIRED_COLUMNS = [
    "Season",
    "Round",
    "DriverCode",
    "Team",
    "CircuitId",
    "FinishPosition",
    "QualifyingPosition",
    "Status",
]

def is_dnf(status):
    """Classify a race status using the existing V1 convention."""
    if pd.isna(status):
        return np.nan

    value = str(status).strip()

    return float(
        not (
            value == "Finished"
            or value == "Lapped"
            or value.startswith("+")
        )
    )

def _rolling_previous(series, window, default):
    """Rolling mean using previous observations only."""
    values = (
        series.shift(1)
        .rolling(window=window, min_periods=1)
        .mean()
    )
    return values.fillna(default)

def _expanding_previous(series, default):
    """Expanding mean using previous observations only."""
    values = series.shift(1).expanding(min_periods=1).mean()
    return values.fillna(default)

def _validate_history(df):
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]

    if missing:
        raise ValueError(
            "Historical data is missing required columns: "
            + ", ".join(missing)
        )

def add_form_features_v2(df):
    """
    Add V2 historical features to race-level driver records.

    Every historical feature is shifted before calculation.
    Current-race qualifying and finishing results are not used
    to calculate that same race's historical form.
    """
    _validate_history(df)

    df = df.copy()

    df = df.sort_values(
        ["Season", "Round", "DriverCode"],
        kind="stable"
    ).reset_index(drop=True)

    numeric_columns = [
        "Season",
        "Round",
        "FinishPosition",
        "QualifyingPosition",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["Dnf"] = df["Status"].map(is_dnf)

    # --------------------------------------------------------
    # 1. Driver finishing form
    # --------------------------------------------------------
    driver_groups = df.groupby("DriverCode", sort=False)

    df["DriverFormFinish"] = driver_groups["FinishPosition"].transform(
        lambda s: _rolling_previous(s, DRIVER_WINDOW, DEFAULT_FINISH)
    )

    # --------------------------------------------------------
    # 2. Driver qualifying form from previous races
    # --------------------------------------------------------
    df["DriverFormQuali"] = driver_groups["QualifyingPosition"].transform(
        lambda s: _rolling_previous(s, DRIVER_WINDOW, DEFAULT_QUALI)
    )

    # --------------------------------------------------------
    # 3. Driver DNF rate from previous races
    # --------------------------------------------------------
    df["DriverDnfRate"] = driver_groups["Dnf"].transform(
        lambda s: _rolling_previous(s, DNF_WINDOW, DEFAULT_DNF)
    )

    # --------------------------------------------------------
    # 4. Driver finishing trend
    # Negative = improving recent finishing positions.
    # Positive = worsening recent finishing positions.
    # --------------------------------------------------------
    short_form = driver_groups["FinishPosition"].transform(
        lambda s: s.shift(1).rolling(
            TREND_SHORT_WINDOW, min_periods=1
        ).mean()
    )

    long_form = driver_groups["FinishPosition"].transform(
        lambda s: s.shift(1).rolling(
            TREND_LONG_WINDOW, min_periods=1
        ).mean()
    )

    df["DriverFinishTrend"] = short_form - long_form
    df["DriverFinishTrend"] = df["DriverFinishTrend"].fillna(0.0)

    # --------------------------------------------------------
    # 5. Driver historical performance at this circuit
    # --------------------------------------------------------
    df["CircuitFormFinish"] = (
        df.groupby(
            ["DriverCode", "CircuitId"],
            sort=False
        )["FinishPosition"].transform(
            lambda s: _expanding_previous(s, DEFAULT_FINISH)
        )
    )

    df["DriverCircuitQuali"] = (
        df.groupby(
            ["DriverCode", "CircuitId"],
            sort=False
        )["QualifyingPosition"].transform(
            lambda s: _expanding_previous(s, DEFAULT_QUALI)
        )
    )

    # --------------------------------------------------------
    # 6. Build one record per team per race
    # --------------------------------------------------------
    team_races = (
        df.groupby(
            ["Season", "Round", "Team", "CircuitId"],
            sort=False,
            dropna=False
        )
        .agg(
            TeamRaceFinish=("FinishPosition", "mean"),
            TeamRaceQuali=("QualifyingPosition", "mean"),
            TeamRaceDnfRate=("Dnf", "mean"),
        )
        .reset_index()
        .sort_values(["Season", "Round"], kind="stable")
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # 7. Team finishing form
    # --------------------------------------------------------
    team_races["TeamFormFinish"] = (
        team_races.groupby("Team", sort=False)["TeamRaceFinish"]
        .transform(
            lambda s: _rolling_previous(
                s, TEAM_WINDOW, DEFAULT_FINISH
            )
        )
    )

    # --------------------------------------------------------
    # 8. Team qualifying form
    # --------------------------------------------------------
    team_races["TeamFormQuali"] = (
        team_races.groupby("Team", sort=False)["TeamRaceQuali"]
        .transform(
            lambda s: _rolling_previous(
                s, TEAM_WINDOW, DEFAULT_QUALI
            )
        )
    )

    # --------------------------------------------------------
    # 9. Team DNF rate
    # --------------------------------------------------------
    team_races["TeamDnfRate"] = (
        team_races.groupby("Team", sort=False)["TeamRaceDnfRate"]
        .transform(
            lambda s: _rolling_previous(s, DNF_WINDOW, DEFAULT_DNF)
        )
    )

    # --------------------------------------------------------
    # 10. Team historical form at the same circuit
    # --------------------------------------------------------
    team_races["CircuitTeamForm"] = (
        team_races.groupby(
            ["Team", "CircuitId"],
            sort=False
        )["TeamRaceFinish"].transform(
            lambda s: _expanding_previous(s, DEFAULT_FINISH)
        )
    )

    team_feature_columns = [
        "Season",
        "Round",
        "Team",
        "TeamFormFinish",
        "TeamFormQuali",
        "TeamDnfRate",
        "CircuitTeamForm",
    ]

    df = df.merge(
        team_races[team_feature_columns],
        on=["Season", "Round", "Team"],
        how="left",
        validate="many_to_one",
    )

    # --------------------------------------------------------
    # 11. Final missing-value handling
    # --------------------------------------------------------
    defaults = {
        "DriverFormFinish": DEFAULT_FINISH,
        "TeamFormFinish": DEFAULT_FINISH,
        "CircuitFormFinish": DEFAULT_FINISH,
        "DriverDnfRate": DEFAULT_DNF,
        "DriverFormQuali": DEFAULT_QUALI,
        "TeamFormQuali": DEFAULT_QUALI,
        "DriverFinishTrend": 0.0,
        "TeamDnfRate": DEFAULT_DNF,
        "CircuitTeamForm": DEFAULT_FINISH,
        "DriverCircuitQuali": DEFAULT_QUALI,
    }

    for column, default in defaults.items():
        df[column] = df[column].fillna(default)

    return df

def _features_for_round_v2(
    history,
    roster,
    season,
    round_no,
    circuit_id
):
    """
    Generate features for a future race using only earlier races.
    """
    _validate_history(history)

    before = history[
        (history["Season"] < season)
        | (
            (history["Season"] == season)
            & (history["Round"] < round_no)
        )
    ].copy()

    if before.empty:
        raise ValueError("No earlier races available to calculate V2 form.")

    new = roster.copy()

    required_roster_columns = ["DriverCode", "Team"]

    missing = [
        column for column in required_roster_columns
        if column not in new.columns
    ]

    if missing:
        raise ValueError(
            "Roster is missing required columns: " + ", ".join(missing)
        )

    if "Driver" not in new.columns:
        new["Driver"] = new["DriverCode"]

    if "QualifyingPosition" not in new.columns:
        new["QualifyingPosition"] = np.nan

    new["Season"] = season
    new["Round"] = round_no
    new["CircuitId"] = circuit_id or "unknown"
    new["FinishPosition"] = np.nan
    new["Status"] = np.nan

    combined = pd.concat(
        [before, new],
        ignore_index=True,
        sort=False
    )

    combined = add_form_features_v2(combined)

    mask = (
        (combined["Season"] == season)
        & (combined["Round"] == round_no)
    )

    return combined.loc[mask].reset_index(drop=True)

def next_race_features_v2(
    history,
    season,
    round_no,
    roster,
    circuit_id=None
):
    """
    Pre-qualifying prediction features.

    The supplied roster should represent the drivers expected
    to participate in the target race.
    """
    return _features_for_round_v2(
        history=history,
        roster=roster,
        season=season,
        round_no=round_no,
        circuit_id=circuit_id,
    )

def grid_race_features_v2(
    history,
    season,
    round_no,
    qualifying,
    circuit_id=None
):
    """
    Post-qualifying prediction features.

    The qualifying input must contain:
    DriverCode, Driver, Team, QualifyingPosition.
    """
    required = [
        "DriverCode",
        "Team",
        "QualifyingPosition",
    ]

    missing = [column for column in required if column not in qualifying.columns]

    if missing:
        raise ValueError(
            "Qualifying data is missing required columns: "
            + ", ".join(missing)
        )

    return _features_for_round_v2(
        history=history,
        roster=qualifying,
        season=season,
        round_no=round_no,
        circuit_id=circuit_id,
    )
