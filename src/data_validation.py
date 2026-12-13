"""Quality checks for the AgroVision engineered dataset."""

from pathlib import Path

import pandas as pd


INPUT_PATH = Path("data/processed/up_engineered_dataset.csv")
REPORT_DIR = Path("data/processed/validation")


def validate_dataset(df: pd.DataFrame) -> dict:
    """Run structural, coverage, missing-value and range checks."""

    required_columns = [
        "district",
        "month",
        "NDVI",
        "EVI",
        "NDWI",
        "scene_count",
        "mean_temperature_c",
        "total_precipitation_mm",
        "total_et0_mm",
        "max_wind_speed_kmh",
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    data = df.copy()

    # Parse dates safely
    data["month"] = pd.to_datetime(data["month"], errors="coerce")

    # 1. Missing values
    missing_report = (
        data.isnull()
        .sum()
        .rename("missing_count")
        .reset_index()
        .rename(columns={"index": "column"})
    )

    # 2. Duplicate district-month records
    duplicate_mask = data.duplicated(
        subset=["district", "month"],
        keep=False,
    )
    duplicates = data.loc[duplicate_mask].sort_values(
        ["district", "month"]
    )

    # 3. Monthly coverage by district and year
    valid_dates = data.dropna(subset=["month"]).copy()
    valid_dates["year"] = valid_dates["month"].dt.year
    valid_dates["month_number"] = valid_dates["month"].dt.month

    coverage = (
        valid_dates.groupby(["district", "year"])
        .agg(
            records=("month", "count"),
            months_collected=(
                "month_number",
                lambda values: ", ".join(
                    map(str, sorted(values.unique()))
                ),
            ),
        )
        .reset_index()
    )

    # Expected pilot season: June, July, August, September
    coverage["expected_records"] = 4
    coverage["complete_season"] = coverage["records"] == 4

    # 4. Check physically/analytically suspicious values
    range_checks = {
        "NDVI": (-1, 1),
        "EVI": (-1, 1),
        "NDWI": (-1, 1),
        "total_precipitation_mm": (0, None),
        "total_et0_mm": (0, None),
        "max_wind_speed_kmh": (0, None),
        "scene_count": (0, None),
    }

    invalid_records = []

    for column, (lower, upper) in range_checks.items():
        values = pd.to_numeric(data[column], errors="coerce")

        invalid = pd.Series(False, index=data.index)

        if lower is not None:
            invalid |= values < lower

        if upper is not None:
            invalid |= values > upper

        for index in data.index[invalid.fillna(False)]:
            invalid_records.append({
                "row_index": index,
                "district": data.loc[index, "district"],
                "month": data.loc[index, "month"],
                "column": column,
                "value": data.loc[index, column],
            })

    invalid_ranges = pd.DataFrame(
        invalid_records,
        columns=["row_index", "district", "month", "column", "value"],
    )

    # 5. Summary
    summary = {
        "total_records": len(data),
        "total_features": len(data.columns),
        "total_districts": data["district"].nunique(),
        "total_years": valid_dates["year"].nunique(),
        "duplicate_district_month_records": int(duplicate_mask.sum()),
        "missing_cells": int(data.isnull().sum().sum()),
        "invalid_range_records": len(invalid_ranges),
        "incomplete_district_years": int(
            (~coverage["complete_season"]).sum()
        ),
    }

    return {
        "summary": summary,
        "missing_report": missing_report,
        "duplicates": duplicates,
        "coverage": coverage,
        "invalid_ranges": invalid_ranges,
    }


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}. "
            "Run feature engineering first."
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading engineered dataset...")
    df = pd.read_csv(INPUT_PATH)

    print("Dataset shape:", df.shape)

    results = validate_dataset(df)

    print("\n========== DATA QUALITY SUMMARY ==========")
    for key, value in results["summary"].items():
        print(f"{key}: {value}")

    # Save detailed reports
    results["missing_report"].to_csv(
        REPORT_DIR / "missing_values.csv", index=False
    )
    results["duplicates"].to_csv(
        REPORT_DIR / "duplicate_records.csv", index=False
    )
    results["coverage"].to_csv(
        REPORT_DIR / "district_year_coverage.csv", index=False
    )
    results["invalid_ranges"].to_csv(
        REPORT_DIR / "invalid_ranges.csv", index=False
    )

    print("\n========== DISTRICT-YEAR COVERAGE ==========")
    print(results["coverage"].to_string(index=False))

    print("\n========== INVALID RANGE RECORDS ==========")
    if results["invalid_ranges"].empty:
        print("No out-of-range values found.")
    else:
        print(results["invalid_ranges"].to_string(index=False))

    print("\nReports saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()