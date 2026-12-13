
"""Combine satellite and weather data into ML-ready features."""

from pathlib import Path

import pandas as pd

from src.gee_pipeline import (
    initialize_gee,
    monthly_district_summary,
)
from src.weather_pipeline import (
    get_historical_weather,
    monthly_weather_summary,
)


def build_integrated_dataset(
    district: str,
    start_date: str,
    end_date: str,
    cloud_limit: int = 60,
) -> pd.DataFrame:
    """Build a monthly satellite + weather dataset."""

    # 1. Initialize Google Earth Engine
    initialize_gee()

    # 2. Retrieve satellite indicators
    satellite = monthly_district_summary(
        district,
        start_date,
        end_date,
        cloud_limit,
    )

    # 3. Retrieve daily weather
    daily_weather = get_historical_weather(
        district,
        start_date,
        end_date,
    )

    # 4. Aggregate weather by month
    weather = monthly_weather_summary(daily_weather)

    # 5. Merge satellite and weather datasets
    integrated = pd.merge(
        satellite,
        weather,
        on=["district", "month"],
        how="inner",
        validate="one_to_one",
    )

    if integrated.empty:
        raise ValueError(
            "No matching satellite and weather months were found."
        )

    # 6. Arrange columns
    columns = [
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
        "observation_days",
        "latitude",
        "longitude",
    ]

    integrated = integrated[columns].sort_values("month")

    # 7. Reset index
    integrated = integrated.reset_index(drop=True)

    return integrated


def save_integrated_dataset(
    df: pd.DataFrame,
    district: str,
) -> str:
    """Save the integrated dataset as CSV."""

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{district.lower().replace(' ', '_')}_integrated.csv"
    output_path = output_dir / filename

    df.to_csv(output_path, index=False)

    return str(output_path)
