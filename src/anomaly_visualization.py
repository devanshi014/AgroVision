
"""Visualizations for AgroVision anomaly detection."""

from pathlib import Path

import pandas as pd
import plotly.express as px


INPUT_PATH = Path(
    "data/processed/anomaly_analysis/up_anomaly_results.csv"
)


def load_anomaly_results():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Anomaly results not found: {INPUT_PATH}. "
            "Run src.anomaly_analysis first."
        )

    df = pd.read_csv(INPUT_PATH)
    df["month"] = pd.to_datetime(df["month"])
    df["anomaly_status"] = df["anomaly_status"].astype(str)

    return df


def anomaly_by_district(df):
    counts = (
        df[df["is_anomaly"] == True]
        .groupby("district")
        .size()
        .reset_index(name="anomaly_count")
        .sort_values("anomaly_count", ascending=True)
    )

    return px.bar(
        counts,
        x="anomaly_count",
        y="district",
        orientation="h",
        title="Potential Anomalies by District",
        labels={
            "anomaly_count": "Potential anomaly count",
            "district": "District",
        },
    )



def vegetation_rainfall_scatter(df):
    plot_df = df.copy()

    # Marker sizes must be non-negative.
    # This is only for visual sizing, not model scoring.
    plot_df["plot_size"] = (
        plot_df["anomaly_score"].clip(lower=0) * 500
    ) + 6

    return px.scatter(
        plot_df,
        x="total_precipitation_mm",
        y="NDVI",
        color="anomaly_status",
        size="plot_size",
        hover_data=[
            "district",
            "month",
            "EVI",
            "NDWI",
            "mean_temperature_c",
            "anomaly_score",
        ],
        title="Vegetation Index vs Monthly Rainfall",
        labels={
            "total_precipitation_mm": "Monthly precipitation (mm)",
            "NDVI": "NDVI",
            "anomaly_status": "Detection result",
            "anomaly_score": "Anomaly score",
            "plot_size": "Visual marker size",
        },
    )


def anomaly_score_chart(df):
    top = df.nlargest(20, "anomaly_score").copy()

    top["observation"] = (
        top["district"]
        + " | "
        + top["month"].dt.strftime("%b %Y")
    )

    return px.bar(
        top.sort_values("anomaly_score"),
        x="anomaly_score",
        y="observation",
        color="anomaly_status",
        orientation="h",
        title="Top 20 Most Unusual Observations",
        labels={
            "anomaly_score": "Anomaly score (higher = more unusual)",
            "observation": "District and month",
            "anomaly_status": "Detection result",
        },
    )


def ndvi_anomaly_timeline(df):
    return px.scatter(
        df,
        x="month",
        y="NDVI",
        color="anomaly_status",
        symbol="anomaly_status",
        hover_data=[
            "district",
            "EVI",
            "NDWI",
            "anomaly_score",
        ],
        title="NDVI Observations and Potential Anomalies",
        labels={
            "month": "Observation month",
            "NDVI": "NDVI",
            "anomaly_status": "Detection result",
        },
    )


def run_visualization_tests():
    df = load_anomaly_results()

    print("\n========== ANOMALY VISUALIZATION TEST ==========")
    print(f"Dataset shape: {df.shape}")
    print(f"Potential anomalies: {df['is_anomaly'].sum()}")

    charts = {
        "District anomaly chart": anomaly_by_district(df),
        "Rainfall and NDVI chart": vegetation_rainfall_scatter(df),
        "Anomaly score chart": anomaly_score_chart(df),
        "NDVI timeline": ndvi_anomaly_timeline(df),
    }

    for name, figure in charts.items():
        print(f"{name}: {type(figure).__name__}")

    print("\nAll visualization functions tested successfully.")


if __name__ == "__main__":
    run_visualization_tests()
