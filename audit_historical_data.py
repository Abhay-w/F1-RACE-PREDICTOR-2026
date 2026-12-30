?variant="standard" id="73184" title="Updated historical data audit script"}
```python
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data_cache"

START_YEAR = 2018
END_YEAR = 2025

RESULT_COLUMNS = {
    "Season",
    "Round",
    "DriverCode",
    "FinishPosition",
    "Status",
}

QUALI_COLUMNS = {
    "Season",
    "Round",
    "DriverCode",
    "QualifyingPosition",
}

KEYS = ["Season", "Round", "DriverCode"]


def load_csv(path, required_columns):
    if not path.exists():
        print(f"  ERROR: Missing file: {path.name}")
        return None

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        print(f"  ERROR: Cannot read {path.name}: {exc}")
        return None

    missing = required_columns - set(df.columns)

    if missing:
        print(
            f"  ERROR: {path.name} missing columns: "
            f"{sorted(missing)}"
        )
        return None

    return df


def normalize_keys(df):
    df = df.copy()

    df["Season"] = pd.to_numeric(
        df["Season"], errors="coerce"
    )

    df["Round"] = pd.to_numeric(
        df["Round"], errors="coerce"
    )

    df["DriverCode"] = (
        df["DriverCode"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    return df


def audit_dataset(df, dataset_name, position_column, season):
    issues = []

    if df is None or df.empty:
        return ["Dataset is empty or unavailable"]

    df = df.copy()

    for column in ["Season", "Round", position_column]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    if df["Season"].isna().any():
        issues.append("Missing or invalid Season values")

    if df["Round"].isna().any():
        issues.append("Missing or invalid Round values")

    if df["DriverCode"].isna().any():
        issues.append("Missing DriverCode values")

    if df["DriverCode"].astype(str).str.strip().eq("").any():
        issues.append("Blank DriverCode values")

    if df.duplicated(KEYS).any():
        count = int(df.duplicated(KEYS).sum())
        issues.append(f"{count} duplicate driver/race records")

    if df[position_column].isna().any():
        count = int(df[position_column].isna().sum())
        issues.append(
            f"{count} missing or invalid {position_column} values"
        )

    valid_positions = df[position_column].dropna()

    if (valid_positions < 1).any():
        issues.append("Position values below 1")

    if (valid_positions > 30).any():
        issues.append("Position values above 30")

    if dataset_name == "qualifying":
        duplicate_positions = df.dropna(
            subset=["Round", position_column]
        ).duplicated(
            ["Round", position_column],
            keep=False,
        )

        if duplicate_positions.any():
            affected = df.loc[
                duplicate_positions,
                ["Round", "DriverCode", position_column],
            ]

            issues.append(
                "Duplicate qualifying positions: "
                + affected.to_dict("records").__str__()
            )

    if dataset_name == "results":
        status_counts = (
            df["Status"]
            .fillna("Missing")
            .value_counts()
            .to_dict()
        )
        print(f"  Status distribution: {status_counts}")

    rounds = sorted(
        df["Round"].dropna().astype(int).unique().tolist()
    )

    print(
        f"  {season} {dataset_name}: "
        f"{len(df)} records across {len(rounds)} rounds"
    )

    return issues


def audit_season(season):
    print("\n" + "=" * 65)
    print(f"SEASON {season}")
    print("=" * 65)

    results_path = DATA_DIR / f"results_{season}.csv"
    quali_path = DATA_DIR / f"qualifying_{season}.csv"

    results = load_csv(results_path, RESULT_COLUMNS)
    qualifying = load_csv(quali_path, QUALI_COLUMNS)

    all_issues = []

    if results is not None:
        all_issues.extend(
            [
                f"Results: {issue}"
                for issue in audit_dataset(
                    results,
                    "results",
                    "FinishPosition",
                    season,
                )
            ]
        )

    if qualifying is not None:
        all_issues.extend(
            [
                f"Qualifying: {issue}"
                for issue in audit_dataset(
                    qualifying,
                    "qualifying",
                    "QualifyingPosition",
                    season,
                )
            ]
        )

    if results is not None and qualifying is not None:

        results_normalized = normalize_keys(results)
        quali_normalized = normalize_keys(qualifying)

        results_keys = results_normalized[KEYS].drop_duplicates()
        quali_keys = quali_normalized[KEYS].drop_duplicates()

        merged = results_keys.merge(
            quali_keys,
            on=KEYS,
            how="outer",
            indicator=True,
        )

        missing_quali = merged[
            merged["_merge"] == "left_only"
        ].drop(columns="_merge")

        missing_results = merged[
            merged["_merge"] == "right_only"
        ].drop(columns="_merge")

        matching_count = int(
            (merged["_merge"] == "both").sum()
        )

        print("\n  CROSS-DATASET CHECK")
        print(f"  Matching driver/race records: {matching_count}")
        print(f"  Results without qualifying: {len(missing_quali)}")
        print(f"  Qualifying without results: {len(missing_results)}")

        if not missing_quali.empty:
            print("\n  EXACT RESULTS RECORDS MISSING QUALIFYING:")

            print(
                missing_quali
                .sort_values(["Round", "DriverCode"])
                .to_string(index=False)
            )

            all_issues.append(
                f"{len(missing_quali)} results records "
                "without matching qualifying records"
            )

        if not missing_results.empty:
            print("\n  EXACT QUALIFYING RECORDS MISSING RESULTS:")

            print(
                missing_results
                .sort_values(["Round", "DriverCode"])
                .to_string(index=False)
            )

            all_issues.append(
                f"{len(missing_results)} qualifying records "
                "without matching results records"
            )

    if all_issues:
        print("\n  ISSUES FOUND:")

        for issue in all_issues:
            print(f"  - {issue}")

    else:
        print("\n  No structural issues detected.")

    return all_issues


def main():
    print("F1 HISTORICAL DATA QUALITY AUDIT")
    print(f"Data directory: {DATA_DIR}")
    print(f"Audit period: {START_YEAR}-{END_YEAR}")

    if not DATA_DIR.exists():
        print("\nERROR: data_cache directory not found.")
        raise SystemExit(1)

    total_issues = 0

    for season in range(START_YEAR, END_YEAR + 1):
        issues = audit_season(season)
        total_issues += len(issues)

    print("\n" + "=" * 65)
    print("AUDIT COMPLETE")
    print(f"Total issues reported: {total_issues}")
    print("=" * 65)


if __name__ == "__main__":
    main()
```
