
"""Exploratory anomaly detection for AgroVision."""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


INPUT_PATH = Path("data/processed/up_engineered_dataset.csv")

OUTPUT_DIR = Path("data/processed/anomaly_analysis")
OUTPUT_PATH = OUTPUT_DIR / "up_anomaly_results.csv"

# Features used to identify unusual observations.
# We deliberately exclude district names, coordinates and year.
FEATURES = [
    "NDVI",
    "EVI",
    "NDWI",
    "mean_temperature_c",
    "total_precipitation_mm",
    "total_et0_mm",
    "max_wind_speed_kmh",
    "water_balance_mm",
    "month_sin",
    "month_cos",
]


def run_anomaly_analysis():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)

    print("\n========== AGROVISION ANOMALY ANALYSIS ==========")

    # Check required features.
    missing_columns = [
        col for col in FEATURES if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required features: {missing_columns}"
        )

    # Keep original columns for interpretation.
    results = df.copy()

    # Validate model input.
    X = results[FEATURES].copy()

    if X.isnull().any().any():
        raise ValueError(
            "Missing values found in selected model features."
        )

    if not X.apply(
        lambda column: pd.to_numeric(
            column, errors="coerce"
        ).notna().all()
    ).all():
        raise ValueError("Non-numeric values found in model features.")

    print(f"\nInput observations: {len(X)}")
    print(f"Features used: {len(FEATURES)}")

    # Standardize features before anomaly detection.
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=200,
                    contamination=0.05,
                    random_state=42,
                ),
            ),
        ]
    )

    model.fit(X)

    # Isolation Forest predicts:
    #  1 = normal observation
    # -1 = potential anomaly
    predictions = model.predict(X)

    # Higher score = more unusual observation.
    anomaly_scores = -model.decision_function(X)

    results["anomaly_prediction"] = predictions
    results["anomaly_score"] = anomaly_scores
    results["is_anomaly"] = predictions == -1

    results["anomaly_status"] = results[
        "is_anomaly"
    ].map(
        {
            True: "Potential anomaly",
            False: "Normal observation",
        }
    )

    results = results.sort_values(
        "anomaly_score",
        ascending=False,
    )

    # Save complete results.
    results.to_csv(OUTPUT_PATH, index=False)

    anomalies = results[results["is_anomaly"]]

    print("\n========== RESULTS ==========")
    print(f"Total observations: {len(results)}")
    print(f"Potential anomalies: {len(anomalies)}")
    print(
        f"Potential anomaly percentage: "
        f"{len(anomalies) / len(results) * 100:.2f}%"
    )

    print("\nTOP 15 MOST UNUSUAL OBSERVATIONS")

    display_columns = [
        "district",
        "month",
        "NDVI",
        "EVI",
        "NDWI",
        "total_precipitation_mm",
        "mean_temperature_c",
        "anomaly_score",
        "anomaly_status",
    ]

    print(
        results[display_columns]
        .head(15)
        .round(4)
        .to_string(index=False)
    )

    print("\nPOTENTIAL ANOMALIES BY DISTRICT")

    if anomalies.empty:
        print("No anomalies identified.")
    else:
        print(
            anomalies.groupby("district")
            .size()
            .sort_values(ascending=False)
            .to_string()
        )

    print(f"\nResults saved to: {OUTPUT_PATH}")

    print(
        "\nNOTE: These are statistically unusual observations, "
        "not verified crop-stress cases."
    )

    print("\n========== ANALYSIS COMPLETE ==========")


if __name__ == "__main__":
    run_anomaly_analysis()
