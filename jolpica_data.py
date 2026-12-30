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
    "Season", "Round", "RaceName", "CircuitId",
    "DriverCode", "Driver", "Team", "Grid",
    "FinishPosition", "Status"
]

QUALI_COLS = [
    "Season", "Round", "DriverCode", "Driver",
    "Team", "QualifyingPosition", "QualifyingStatus"
]

SCHEDULE_COLS = [
    "Round", "Race", "Date",
    "CircuitId", "Circuit", "Location"
]

KEYS = ["Season", "Round", "DriverCode"]

_session = None


# ==================================================
# HTTP SESSION
# ==================================================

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

        session.mount(
            "https://",
            HTTPAdapter(max_retries=retry),
        )

        session.headers["User-Agent"] = (
            "f1-race-predictor/3.0"
        )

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
            "Invalid Jolpica response: MRData missing."
        )

    return payload["MRData"]


# ==================================================
# PAGINATION
# ==================================================

def _paginate(path):

    races_by_round = {}
    offset = 0

    while True:

        data = get_json(
            path,
            {
                "limit": PAGE_LIMIT,
                "offset": offset,
            },
        )

        race_table = data.get("RaceTable", {})
        page_races = race_table.get("Races", [])

        actual_offset = int(
            data.get("offset", offset)
        )

        actual_limit = int(
            data.get("limit", PAGE_LIMIT)
        )

        total = int(
            data.get("total", 0)
        )

        if actual_offset != offset:
            raise ValueError(
                f"Unexpected API offset: {actual_offset}"
            )

        if actual_limit <= 0:
            raise ValueError(
                "Invalid API pagination limit."
            )

        if not page_races:

            if offset < total:
                raise ValueError(
                    f"Empty API page at offset {offset}; "
                    f"expected total {total}."
                )

            break

        for race in page_races:

            round_no = str(race.get("round"))

            if round_no not in races_by_round:

                races_by_round[round_no] = {
                    **race,
                    "Results": [],
                    "QualifyingResults": [],
                }

            target = races_by_round[round_no]

            for key in (
                "Results",
                "QualifyingResults",
            ):

                records = race.get(key, [])

                target[key].extend(records)

        next_offset = actual_offset + actual_limit

        if next_offset >= total:
            break

        if next_offset <= offset:
            raise ValueError(
                "Pagination failed to advance."
            )

        offset = next_offset

    return list(races_by_round.values())


# ==================================================
# PARSING HELPERS
# ==================================================

def _int(value):

    try:
        return int(value)

    except (TypeError, ValueError):
        return None


def _driver_fields(item):

    driver = item.get("Driver", {})
    constructor = item.get("Constructor", {})

    code = (
        driver.get("code")
        or driver.get("driverId", "")[:3].upper()
    )

    name = (
        f"{driver.get('givenName', '')} "
        f"{driver.get('familyName', '')}"
    ).strip()

    team = constructor.get("name", "")

    return code, name, team


# ==================================================
# DATA VALIDATION
# ==================================================

def _validate_race_data(
    df,
    required_columns,
    dataset_name,
):

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} missing columns: {missing}"
        )

    if df.empty:
        return df.copy()

    data = df.copy()

    data["Season"] = pd.to_numeric(
        data["Season"],
        errors="coerce",
    )

    data["Round"] = pd.to_numeric(
        data["Round"],
        errors="coerce",
    )

    data["DriverCode"] = (
        data["DriverCode"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    data = data.dropna(
        subset=[
            "Season",
            "Round",
            "DriverCode",
        ]
    )

    data = data[
        (data["Season"] > 0)
        & (data["Round"] > 0)
        & (data["DriverCode"] != "")
    ]

    duplicates = data.duplicated(
        KEYS,
        keep=False,
    )

    if duplicates.any():

        examples = data.loc[
            duplicates,
            KEYS,
        ].head(10)

        raise ValueError(
            f"{dataset_name} contains duplicate "
            f"race-driver records:\n{examples}"
        )

    return data.reset_index(drop=True)


# ==================================================
# RACE RESULTS
# ==================================================

def _parse_results(season, races):

    rows = []

    for race in races:

        for item in race.get("Results", []):

            code, name, team = _driver_fields(item)

            rows.append({

                "Season": season,

                "Round": _int(
                    race.get("round")
                ),

                "RaceName": race.get(
                    "raceName", ""
                ),

                "CircuitId": race.get(
                    "Circuit", {}
                ).get("circuitId", ""),

                "DriverCode": code,

                "Driver": name,

                "Team": team,

                "Grid": _int(
                    item.get("grid")
                ),

                "FinishPosition": _int(
                    item.get("position")
                ),

                "Status": item.get(
                    "status", ""
                ),

            })

    return pd.DataFrame(
        rows,
        columns=RESULT_COLS,
    )


# ==================================================
# QUALIFYING RESULTS
# ==================================================

def _parse_quali(season, races):

    rows = []

    for race in races:

        for item in race.get(
            "QualifyingResults", []
        ):

            code, name, team = _driver_fields(item)

            position = _int(
                item.get("position")
            )

            # This describes API availability only.
            # It does not claim official classification
            # or disqualification status.

            if position is not None:
                availability = "API_REPORTED"
            else:
                availability = "POSITION_UNAVAILABLE"

            rows.append({

                "Season": season,

                "Round": _int(
                    race.get("round")
                ),

                "DriverCode": code,

                "Driver": name,

                "Team": team,

                "QualifyingPosition": position,

                "QualifyingStatus": availability,

            })

    return pd.DataFrame(
        rows,
        columns=QUALI_COLS,
    )


# ==================================================
# CACHE MANAGEMENT
# ==================================================

def _is_fresh(path, season):

    if not path.exists():
        return False

    current_year = dt.date.today().year

    if season < current_year:
        return True

    age = time.time() - path.stat().st_mtime

    return (
        0 <= age < CURRENT_SEASON_TTL
    )


def _cached(
    name,
    season,
    fetch,
    columns,
    refresh=False,
):

    path = CACHE_DIR / f"{name}_{season}.csv"

    if not refresh and _is_fresh(path, season):

        try:

            cached = pd.read_csv(path)

            missing = [
                column
                for column in columns
                if column not in cached.columns
            ]

            if missing:
                raise ValueError(
                    f"Cache missing columns: {missing}"
                )

            if name in (
                "results",
                "qualifying",
            ):

                cached = _validate_race_data(
                    cached,
                    columns,
                    f"{season} cached {name}",
                )

            print(
                f"[jolpica_data] Using cache: "
                f"{path.name}"
            )

            return cached

        except (
            OSError,
            ValueError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ) as exc:

            print(
                f"[jolpica_data] Invalid cache: "
                f"{exc}. Refreshing."
            )

    df = fetch()

    if df.empty:
        return pd.DataFrame(columns=columns)

    missing = [
        column
        for column in columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Downloaded {name} missing columns: {missing}"
        )

    if name in (
        "results",
        "qualifying",
    ):

        df = _validate_race_data(
            df,
            columns,
            f"{season} downloaded {name}",
        )

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(".tmp")

    try:

        df.to_csv(
            temporary_path,
            index=False,
        )

        temporary_path.replace(path)

    finally:

        if temporary_path.exists():
            temporary_path.unlink()

    print(
        f"[jolpica_data] Saved cache: "
        f"{path.name}"
    )

    return df


# ==================================================
# SEASON DATA
# ==================================================

def season_results(season, refresh=False):

    def fetch():

        races = _paginate(
            f"{season}/results.json"
        )

        return _parse_results(
            season,
            races,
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

        return _parse_quali(
            season,
            races,
        )

    return _cached(
        "qualifying",
        season,
        fetch,
        QUALI_COLS,
        refresh,
    )


# ==================================================
# RACE SCHEDULE
# ==================================================

def fetch_schedule(year, refresh=False):

    def fetch():

        data = get_json(
            f"{year}.json",
            {"limit": 100},
        )

        rows = []

        for race in data.get(
            "RaceTable", {}
        ).get("Races", []):

            circuit = race.get(
                "Circuit", {}
            )

            place = circuit.get(
                "Location", {}
            )

            rows.append({

                "Round": _int(
                    race.get("round")
                ),

                "Race": race.get(
                    "raceName", ""
                ),

                "Date": race.get(
                    "date", ""
                ),

                "CircuitId": circuit.get(
                    "circuitId", ""
                ),

                "Circuit": circuit.get(
                    "circuitName", ""
                ),

                "Location": (
                    f"{place.get('locality', '')}, "
                    f"{place.get('country', '')}"
                ).strip(", "),

            })

        return pd.DataFrame(
            rows,
            columns=SCHEDULE_COLS,
        )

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


# ==================================================
# SINGLE RACE RETRIEVAL
# ==================================================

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


# ==================================================
# TRAINING DATA
# ==================================================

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

    for year in range(
        start_year,
        end_year + 1,
    ):

        results = season_results(
            year,
            refresh,
        )

        if results.empty:
            continue

        quali = season_qualifying(
            year,
            refresh,
        )

        if quali.empty:

            print(
                f"[jolpica_data] No qualifying data "
                f"for {year}."
            )

            if require_qualifying:
                continue

            merged = results.copy()

            merged["QualifyingPosition"] = float("nan")

            merged["QualifyingStatus"] = "NO_RECORD"

        else:

            merged = results.merge(
                quali[
                    [
                        "Season",
                        "Round",
                        "DriverCode",
                        "QualifyingPosition",
                        "QualifyingStatus",
                    ]
                ],

                on=KEYS,

                how="left",

                validate="one_to_one",

            )

            merged["QualifyingStatus"] = (
                merged["QualifyingStatus"]
                .fillna("NO_RECORD")
            )

        matched = int(
            merged["QualifyingPosition"].notna().sum()
        )

        missing = len(merged) - matched

        print(
            f"[jolpica_data] {year}: "
            f"{matched} records with qualifying positions; "
            f"{missing} without numeric positions."
        )

        if require_qualifying:

            merged = merged.dropna(
                subset=["QualifyingPosition"]
            )

        frames.append(merged)

    if not frames:

        raise ValueError(
            "No historical training data retrieved."
        )

    data = pd.concat(
        frames,
        ignore_index=True,
    )

    data = data.dropna(
        subset=["FinishPosition"]
    )

    data = data.sort_values(
        [
            "Season",
            "Round",
            "FinishPosition",
        ],
        kind="stable",
    ).reset_index(drop=True)

    return data
