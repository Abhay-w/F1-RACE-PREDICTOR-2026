import datetime as dt
import time
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BASE_URL = "https://api.jolpi.ca/ergast/f1"
CACHE_DIR = Path(__file__).resolve().parent / "data_cache"

SLEEP_SECONDS = 0.5
PAGE_LIMIT = 100
CURRENT_SEASON_TTL = 6 * 3600

RESULT_COLS = [
    "Season", "Round", "RaceName", "CircuitId", "DriverCode",
    "Driver", "Team", "Grid", "FinishPosition", "Status"
]

QUALI_COLS = [
    "Season", "Round", "DriverCode", "Driver", "Team",
    "QualifyingPosition"
]

SCHEDULE_COLS = [
    "Round", "Race", "Date", "CircuitId", "Circuit", "Location"
]

_session = None


# --------------------------------------------------
# HTTP SESSION AND API
# --------------------------------------------------

def _get_session():
    global _session

    if _session is None:
        retry = Retry(
            total=6,
            connect=6,
            read=6,
            backoff_factor=1.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
            respect_retry_after_header=True,
        )

        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=retry))
        session.headers["User-Agent"] = "f1-race-predictor/2.0"

        _session = session

    return _session


def get_json(path, params=None):
    time.sleep(SLEEP_SECONDS)

    response = _get_session().get(
        f"{BASE_URL}/{path}",
        params=params,
        timeout=30,
    )

    response.raise_for_status()

    payload = response.json()

    if "MRData" not in payload:
        raise ValueError(
            "Invalid Jolpica API response: MRData missing."
        )

    return payload["MRData"]


# --------------------------------------------------
# PAGINATION
# --------------------------------------------------

def _paginate(path):
    races = []
    offset = 0

    while True:
        data = get_json(
            path,
            {"limit": PAGE_LIMIT, "offset": offset},
        )

        race_table = data.get("RaceTable", {})
        page_races = race_table.get("Races", [])

        races.extend(page_races)

        total = int(data.get("total", 0))

        if not page_races or offset + len(page_races) >= total:
            break

        offset += len(page_races)

    return races


# --------------------------------------------------
# PARSING HELPERS
# --------------------------------------------------

def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _driver_fields(item):
    driver = item.get("Driver", {})
    constructors = item.get("Constructor", {})

    code = (
        driver.get("code")
        or driver.get("driverId", "")[:3].upper()
    )

    name = (
        f"{driver.get('givenName', '')} "
        f"{driver.get('familyName', '')}"
    ).strip()

    team = constructors.get("name", "")

    return code, name, team


# --------------------------------------------------
# RACE RESULTS
# --------------------------------------------------

def _parse_results(season, races):
    rows = []

    for race in races:
        for item in race.get("Results", []):
            code, name, team = _driver_fields(item)

            rows.append({
                "Season": season,
                "Round": _int(race.get("round")),
                "RaceName": race.get("raceName", ""),
                "CircuitId": race.get("Circuit", {}).get(
                    "circuitId", ""
                ),
                "DriverCode": code,
                "Driver": name,
                "Team": team,
                "Grid": _int(item.get("grid")),
                "FinishPosition": _int(item.get("position")),
                "Status": item.get("status", ""),
            })

    return pd.DataFrame(rows, columns=RESULT_COLS)


# --------------------------------------------------
# QUALIFYING RESULTS
# --------------------------------------------------

def _parse_quali(season, races):
    rows = []

    for race in races:
        for item in race.get("QualifyingResults", []):
            code, name, team = _driver_fields(item)

            rows.append({
                "Season": season,
                "Round": _int(race.get("round")),
                "DriverCode": code,
                "Driver": name,
                "Team": team,
                "QualifyingPosition": _int(item.get("position")),
            })

    return pd.DataFrame(rows, columns=QUALI_COLS)


# --------------------------------------------------
# DATA VALIDATION
# --------------------------------------------------

def _validate_race_data(df, required_columns, dataset_name):
    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} missing required columns: {missing}"
        )

    if df.empty:
        return df.copy()

    data = df.copy()

    data["Season"] = pd.to_numeric(
        data["Season"], errors="coerce"
    )

    data["Round"] = pd.to_numeric(
        data["Round"], errors="coerce"
    )

    data["DriverCode"] = (
        data["DriverCode"].astype("string").str.strip()
    )

    data = data.dropna(
        subset=["Season", "Round", "DriverCode"]
    )

    data = data[
        (data["Season"] > 0)
        & (data["Round"] > 0)
        & (data["DriverCode"] != "")
    ]

    duplicates = data.duplicated(
        ["Season", "Round", "DriverCode"],
        keep=False,
    )

    if duplicates.any():
        examples = data.loc[
            duplicates,
            ["Season", "Round", "DriverCode"],
        ].head(5)

        raise ValueError(
            f"{dataset_name} contains duplicate "
            f"race-driver records:\n{examples}"
        )

    return data.reset_index(drop=True)


# --------------------------------------------------
# CACHE MANAGEMENT
# --------------------------------------------------

def _is_fresh(path, season):
    if not path.exists():
        return False

    current_year = dt.date.today().year

    # Historical seasons are treated as stable.
    if season < current_year:
        return True

    age_seconds = time.time() - path.stat().st_mtime

    return 0 <= age_seconds < CURRENT_SEASON_TTL


def _cached(name, season, fetch, columns, refresh=False):
    path = CACHE_DIR / f"{name}_{season}.csv"

    # Check existing cache.
    if not refresh and _is_fresh(path, season):
        try:
            cached_df = pd.read_csv(path)

            missing = [
                col for col in columns
                if col not in cached_df.columns
            ]

            if missing:
                raise ValueError(
                    f"Cache missing required columns: {missing}"
                )

            if name in ("results", "qualifying"):
                cached_df = _validate_race_data(
                    cached_df,
                    columns,
                    f"{season} cached {name}",
                )

            print(
                f"[jolpica_data] Using validated cache: "
                f"{path.name}"
            )

            return cached_df

        except (
            OSError,
            ValueError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ) as exc:
            print(
                f"[jolpica_data] Invalid cache: {path.name}. "
                f"Reason: {exc}. Downloading again."
            )

    # Download fresh data.
    df = fetch()

    if df.empty:
        return pd.DataFrame(columns=columns)

    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Downloaded {name} data missing columns: {missing}"
        )

    if name in ("results", "qualifying"):
        df = _validate_race_data(
            df,
            columns,
            f"{season} downloaded {name}",
        )

    # Save validated data safely.
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(".tmp")

    try:
        df.to_csv(temporary_path, index=False)
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print(
        f"[jolpica_data] Saved validated cache: {path.name}"
    )

    return df


# --------------------------------------------------
# SEASON DATA
# --------------------------------------------------

def season_results(season, refresh=False):
    def fetch():
        races = _paginate(
            f"{season}/results.json"
        )

        df = _parse_results(season, races)

        return _validate_race_data(
            df,
            RESULT_COLS,
            f"{season} race results",
        )

    return _cached(
        "results",
        season,
        fetch,
        RESULT_COLS,
        refresh,
    )


def season_qualifying(season, refresh=False):
    def fetch():
        races = _paginate(
            f"{season}/qualifying.json"
        )

        df = _parse_quali(season, races)

        return _validate_race_data(
            df,
            QUALI_COLS,
            f"{season} qualifying results",
        )

    return _cached(
        "qualifying",
        season,
        fetch,
        QUALI_COLS,
        refresh,
    )


# --------------------------------------------------
# RACE SCHEDULE
# --------------------------------------------------

def fetch_schedule(year, refresh=False):
    def fetch():
        data = get_json(
            f"{year}.json",
            {"limit": 100},
        )

        rows = []

        for race in data.get("RaceTable", {}).get("Races", []):
            circuit = race.get("Circuit", {})
            place = circuit.get("Location", {})

            rows.append({
                "Round": _int(race.get("round")),
                "Race": race.get("raceName", ""),
                "Date": race.get("date", ""),
                "CircuitId": circuit.get("circuitId", ""),
                "Circuit": circuit.get("circuitName", ""),
                "Location": (
                    f"{place.get('locality', '')}, "
                    f"{place.get('country', '')}"
                ).strip(", "),
            })

        return pd.DataFrame(rows, columns=SCHEDULE_COLS)

    schedule = _cached(
        "schedule",
        year,
        fetch,
        SCHEDULE_COLS,
        refresh,
    )

    return schedule.sort_values(
        "Round"
    ).reset_index(drop=True)


# --------------------------------------------------
# SINGLE RACE RETRIEVAL
# --------------------------------------------------

def fetch_qualifying(year, round_no):
    data = season_qualifying(year)

    return data[
        data["Round"] == round_no
    ].reset_index(drop=True)


def fetch_results(year, round_no):
    data = season_results(year)

    return data[
        data["Round"] == round_no
    ].reset_index(drop=True)


# --------------------------------------------------
# TRAINING DATA
# --------------------------------------------------

def fetch_race_training_data(
    start_year=2018,
    end_year=2025,
    refresh=False,
    require_qualifying=True,
):
    if start_year > end_year:
        raise ValueError(
            "start_year cannot be greater than end_year."
        )

    frames = []

    for year in range(start_year, end_year + 1):
        results = season_results(year, refresh)

        if results.empty:
            print(
                f"[jolpica_data] WARNING: "
                f"no race results for {year}"
            )
            continue

        if require_qualifying:
            quali = season_qualifying(year, refresh)

            if quali.empty:
                print(
                    f"[jolpica_data] WARNING: "
                    f"no qualifying data for {year}"
                )
                continue

            merged = results.merge(
                quali[
                    [
                        "Season",
                        "Round",
                        "DriverCode",
                        "QualifyingPosition",
                    ]
                ],
                on=[
                    "Season",
                    "Round",
                    "DriverCode",
                ],
                how="left",
                validate="one_to_one",
                indicator=True,
            )

            unmatched = int(
                (merged["_merge"] != "both").sum()
            )

            if unmatched:
                print(
                    f"[jolpica_data] WARNING: "
                    f"{unmatched} result records in {year} "
                    "have no matching qualifying record."
                )

            merged = merged.drop(columns="_merge")

        else:
            merged = results.copy()
            merged["QualifyingPosition"] = float("nan")

        frames.append(merged)

    if not frames:
        raise ValueError(
            "No historical data retrieved. "
            "Check your connection or the Jolpica API."
        )

    data = pd.concat(
        frames,
        ignore_index=True,
    )

    data = data.dropna(
        subset=["FinishPosition"]
    )

    if require_qualifying:
        data = data.dropna(
            subset=["QualifyingPosition"]
        )

    data = data.sort_values(
        ["Season", "Round", "FinishPosition"],
        kind="stable",
    ).reset_index(drop=True)

    return data
