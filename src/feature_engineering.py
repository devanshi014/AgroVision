
"""Feature engineering for AgroVision environmental data."""

from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path("data/processed/up_integrated_dataset.csv")
OUTPUT_PATH = Path("data/processed/up_engineered_dataset.csv")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create temporal, weather and vegetation features."""

    data = df.copy()

    required_columns = [
        "district",
        "month",
        "NDVI",
        "EVI",
        "NDWI",
        "total_precipitation_mm",
        "total_et0_mm",
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Required columns missing: {missing}"
        )

    # Parse monthly date
    data["month"] = pd.to_datetime(
        data["month"],
        format="%Y-%m",
        errors="raise",
    )

    data = data.sort_values(
        ["district", "month"]
    ).reset_index(drop=True)

    # ------------------------------------------
    # 1. TEMPORAL FEATURES
    # ------------------------------------------

    data["year"] = data["month"].dt.year
    data["month_number"] = data["month"].dt.month

    # June = 1, July = 2, August = 3, September = 4
    data["monsoon_month"] = (
        data["month_number"] - 5
    )

    # Cyclical month encoding
    data["month_sin"] = np.sin(
        2 * np.pi * data["month_number"] / 12
    )

    data["month_cos"] = np.cos(
        2 * np.pi * data["month_number"] / 12
    )

    # ------------------------------------------
    # 2. WEATHER FEATURES
    # ------------------------------------------

    data["water_balance_mm"] = (
        data["total_precipitation_mm"]
        - data["total_et0_mm"]
    )

    data["precipitation_et0_ratio"] = (
        data["total_precipitation_mm"]
        / data["total_et0_mm"].replace(0, np.nan)
    )

    # ------------------------------------------
    # 3. PREVIOUS MONTH VEGETATION FEATURES
    # ------------------------------------------

    vegetation_columns = [
        "NDVI",
        "EVI",
        "NDWI",
    ]

    grouped = data.groupby(
        ["district", "year"],
        sort=False,
    )

    # Previous observed month within the same district and year
    month_gap = grouped["month"].diff().dt.days

    # Only accept a lag when observations are exactly
    # one calendar month apart.
    previous_month = (
        grouped["month"]
        .shift(1)
    )

    consecutive_months = (
        data["month"].dt.to_period("M")
        - previous_month.dt.to_period("M")
    ).apply(
        lambda value: value.n if pd.notna(value) else 0
    ) == 1

    for column in vegetation_columns:

        lag_column = f"{column}_lag1"

        data[lag_column] = (
            grouped[column].shift(1)
            .where(consecutive_months)
        )

        data[f"{column}_change"] = (
            data[column] - data[lag_column]
        )

    # ------------------------------------------
    # 4. FINAL ORGANIZATION
    # ------------------------------------------

    data = data.sort_values(
        ["district", "month"]
    ).reset_index(drop=True)

    return data


def main():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}. "
            "Run the batch collection pipeline first."
        )

    print("Loading integrated dataset...")

    df = pd.read_csv(INPUT_PATH)

    print("Original shape:", df.shape)

    engineered = engineer_features(df)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    engineered.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\nFeature engineering completed.")

    print("Original rows:", len(df))
    print("Engineered rows:", len(engineered))
    print("Total features:", len(engineered.columns))
    print("Districts:", engineered["district"].nunique())

    print("\nMissing values:")
    print(engineered.isnull().sum())

    print("\nPreview:")
    print(engineered.head(10).to_string(index=False))

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
