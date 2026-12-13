
"""ML readiness audit for the AgroVision dataset."""

from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/processed/up_engineered_dataset.csv")


def run_ml_readiness_audit():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. "
            "Run feature engineering first."
        )

    df = pd.read_csv(DATA_PATH)

    print("\n========== AGROVISION ML READINESS AUDIT ==========")

    print("\n1. DATASET OVERVIEW")
    print(f"Shape: {df.shape}")
    print(f"Districts: {df['district'].nunique()}")
    print(f"Years: {sorted(df['year'].dropna().unique())}")
    print(f"Date range: {df['month'].min()} to {df['month'].max()}")

    print("\n2. AVAILABLE FEATURES")
    for column in df.columns:
        print(f"- {column}: {df[column].dtype}")

    print("\n3. MISSING VALUES")
    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if missing.empty:
        print("No missing values.")
    else:
        print(missing.to_string())

    print("\n4. VEGETATION INDEX DISTRIBUTION")
    vegetation_columns = ["NDVI", "EVI", "NDWI"]

    print(
        df[vegetation_columns]
        .describe()
        .round(4)
        .to_string()
    )

    print("\n5. WEATHER FEATURE DISTRIBUTION")
    weather_columns = [
        "mean_temperature_c",
        "total_precipitation_mm",
        "total_et0_mm",
        "max_wind_speed_kmh",
    ]

    print(
        df[weather_columns]
        .describe()
        .round(2)
        .to_string()
    )

    print("\n6. POTENTIAL TARGET CHECK")

    possible_targets = [
        "crop_stress",
        "stress_label",
        "drought_label",
        "yield",
        "crop_yield",
        "ground_truth",
    ]

    found_targets = [
        column for column in possible_targets
        if column in df.columns
    ]

    if found_targets:
        print("Potential target columns:", found_targets)
        for column in found_targets:
            print(f"\n{column} distribution:")
            print(df[column].value_counts(dropna=False).to_string())
    else:
        print("No verified crop-stress or yield target found.")
        print("Supervised classification/regression is not ready.")

    print("\n7. RECORDS PER DISTRICT")
    print(df.groupby("district").size().to_string())

    print("\n8. RECORDS PER YEAR")
    print(df.groupby("year").size().to_string())

    print("\n9. ML READINESS")
    print("Feature dataset is available for exploratory analysis.")
    print(
        "A supervised crop-stress model requires an independently "
        "verified target."
    )

    print("\n========== AUDIT COMPLETE ==========")


if __name__ == "__main__":
    run_ml_readiness_audit()
