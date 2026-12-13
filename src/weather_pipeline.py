
"""Historical weather data pipeline using Open-Meteo."""

import requests
import pandas as pd


GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"



def get_district_coordinates(district: str) -> tuple[float, float]:
    """Find representative weather coordinates for a UP district."""

    aliases = {
        "Gautam Buddha Nagar": [
            "Gautam Buddha Nagar",
            "Gautambudhnagar",
            "Noida",
        ],
        "Kanpur Nagar": [
            "Kanpur Nagar",
            "Kanpur",
        ],
    }

    search_names = aliases.get(district, [district])

    for search_name in search_names:
        response = requests.get(
            GEOCODING_URL,
            params={
                "name": search_name,
                "count": 10,
                "language": "en",
                "format": "json",
            },
            timeout=30,
        )

        response.raise_for_status()
        results = response.json().get("results", [])

        matches = [
            item for item in results
            if item.get("country_code") == "IN"
            and item.get("admin1", "").strip().lower() == "uttar pradesh"
        ]

        if matches:
            location = matches[0]

            print(
                f"Weather location for {district}: "
                f"{location.get('name')}, "
                f"{location.get('admin1')}"
            )

            return (
                float(location["latitude"]),
                float(location["longitude"]),
            )

    raise ValueError(
        f"Could not find coordinates for {district}, Uttar Pradesh. "
        f"Tried: {search_names}"
    )



def get_historical_weather(
    district: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Retrieve historical daily weather for a district."""

    latitude, longitude = get_district_coordinates(district)

    response = requests.get(
        WEATHER_URL,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date,
            "end_date": end_date,
            "daily": [
                "temperature_2m_mean",
                "precipitation_sum",
                "et0_fao_evapotranspiration",
                "wind_speed_10m_max",
            ],
            "timezone": "Asia/Kolkata",
        },
        timeout=60,
    )

    response.raise_for_status()

    daily = response.json().get("daily")

    if not daily or not daily.get("time"):
        raise ValueError("No historical weather data returned.")

    weather = pd.DataFrame(daily)

    weather = weather.rename(
        columns={
            "time": "date",
            "temperature_2m_mean": "mean_temperature_c",
            "precipitation_sum": "precipitation_mm",
            "et0_fao_evapotranspiration": "et0_mm",
            "wind_speed_10m_max": "max_wind_speed_kmh",
        }
    )

    weather["date"] = pd.to_datetime(weather["date"])

    weather["district"] = district
    weather["latitude"] = latitude
    weather["longitude"] = longitude

    return weather


def monthly_weather_summary(weather: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily weather observations into monthly features."""

    data = weather.copy()

    data["month"] = data["date"].dt.to_period("M").astype(str)

    monthly = (
        data.groupby(["district", "month"], as_index=False)
        .agg(
            mean_temperature_c=("mean_temperature_c", "mean"),
            total_precipitation_mm=("precipitation_mm", "sum"),
            total_et0_mm=("et0_mm", "sum"),
            max_wind_speed_kmh=("max_wind_speed_kmh", "max"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            observation_days=("date", "count"),
        )
    )

    return monthly
