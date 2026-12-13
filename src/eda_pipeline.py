
"""Exploratory data analysis for AgroVision."""

import pandas as pd
import plotly.express as px


VEGETATION_COLUMNS = ["NDVI", "EVI", "NDWI"]

WEATHER_COLUMNS = [
    "mean_temperature_c",
    "total_precipitation_mm",
    "total_et0_mm",
]


def load_integrated_dataset(path):
    """Load and prepare the integrated satellite-weather dataset."""
    df = pd.read_csv(path)

    if "month" in df.columns:
        dates = pd.to_datetime(df["month"], errors="coerce")
        df["year"] = dates.dt.year
        df["month_number"] = dates.dt.month

    elif {"year", "month_number"}.issubset(df.columns):
        pass

    else:
        raise ValueError("Dataset must contain month or year and month_number.")

    return df


def vegetation_trends(df):
    """Plot monthly average vegetation indices across districts."""
    required = ["month", *VEGETATION_COLUMNS]
    data = df.copy()

    if "month" not in data.columns:
        data["month"] = (
            data["year"].astype(str)
            + "-"
            + data["month_number"].astype(str).str.zfill(2)
        )

    monthly = (
        data.groupby("month", as_index=False)[VEGETATION_COLUMNS]
        .mean()
        .sort_values("month")
    )

    melted = monthly.melt(
        id_vars=["month"],
        value_vars=VEGETATION_COLUMNS,
        var_name="Index",
        value_name="Value",
    )

    return px.line(
        melted,
        x="month",
        y="Value",
        color="Index",
        markers=True,
        title="Monthly Vegetation Index Trends Across UP Districts",
        labels={"month": "Year-Month", "Value": "Mean Index Value"},
    )


def weather_trends(df):
    """Plot monthly average weather patterns across districts."""
    data = df.copy()

    if "month" not in data.columns:
        data["month"] = (
            data["year"].astype(str)
            + "-"
            + data["month_number"].astype(str).str.zfill(2)
        )

    monthly = (
        data.groupby("month", as_index=False)[WEATHER_COLUMNS]
        .mean()
        .sort_values("month")
    )

    melted = monthly.melt(
        id_vars=["month"],
        value_vars=WEATHER_COLUMNS,
        var_name="Weather Feature",
        value_name="Value",
    )

    return px.line(
        melted,
        x="month",
        y="Value",
        color="Weather Feature",
        markers=True,
        title="Monthly Weather Trends Across UP Districts",
        labels={"month": "Year-Month", "Value": "Average Value"},
    )


def district_comparison(df):
    """Compare average vegetation indices across districts."""
    district_data = (
        df.groupby("district", as_index=False)[VEGETATION_COLUMNS]
        .mean()
        .sort_values("NDVI", ascending=False)
    )

    melted = district_data.melt(
        id_vars=["district"],
        value_vars=VEGETATION_COLUMNS,
        var_name="Index",
        value_name="Mean Value",
    )

    return px.bar(
        melted,
        x="district",
        y="Mean Value",
        color="Index",
        barmode="group",
        title="Average Vegetation Index Comparison by District",
        labels={"district": "District", "Mean Value": "Mean Index"},
    )


def yearly_vegetation_trends(df):
    """Compare average vegetation indices across years."""
    yearly = (
        df.groupby("year", as_index=False)[VEGETATION_COLUMNS]
        .mean()
        .sort_values("year")
    )

    melted = yearly.melt(
        id_vars=["year"],
        value_vars=VEGETATION_COLUMNS,
        var_name="Index",
        value_name="Value",
    )

    return px.line(
        melted,
        x="year",
        y="Value",
        color="Index",
        markers=True,
        title="Year-wise Vegetation Index Trends",
        labels={"year": "Year", "Value": "Mean Index Value"},
    )


def weather_vegetation_relationship(df):
    """Explore precipitation and NDVI relationship."""
    return px.scatter(
        df,
        x="total_precipitation_mm",
        y="NDVI",
        color="year",
        hover_data=["district", "month_number"],
        title="Precipitation vs NDVI",
        labels={
            "total_precipitation_mm": "Monthly Precipitation (mm)",
            "NDVI": "NDVI",
        },
    )


def correlation_analysis(df):
    """Calculate correlations among relevant numeric features."""
    columns = (
        VEGETATION_COLUMNS
        + WEATHER_COLUMNS
        + ["scene_count", "max_wind_speed_kmh"]
    )

    available = [column for column in columns if column in df.columns]

    return df[available].corr()


def data_quality_report(df):
    """Generate a basic data-quality report."""
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe(),
    }
