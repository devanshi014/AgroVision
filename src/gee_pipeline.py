"""Google Earth Engine pipeline for district-level vegetation summaries."""
from __future__ import annotations

import os
import ee
import pandas as pd

from config.settings import GAUL_LEVEL2, SENTINEL_COLLECTION


def initialize_gee() -> None:
    """Initialize Earth Engine using the configured Cloud project."""
    project = os.getenv("EE_PROJECT")
    if not project:
        raise RuntimeError(
            "EE_PROJECT is not set. In PowerShell run: "
            '$env:EE_PROJECT = "YOUR_GOOGLE_CLOUD_PROJECT_ID"'
        )
    try:
        ee.Initialize(project=project)
    except Exception as exc:
        raise RuntimeError(
            "Could not initialize Earth Engine. Run `earthengine authenticate` "
            "and verify that your Cloud project is registered for Earth Engine."
        ) from exc




def get_district_geometry(district: str):
    """Get the GAUL 2025 geometry for a Uttar Pradesh district."""

    districts = ee.FeatureCollection("FAO/GAUL/2025/level2")

    up = (
        districts
        .filter(ee.Filter.eq("GAUL0_NAME", "India"))
        .filter(ee.Filter.eq("GAUL1_NAME", "Uttar Pradesh"))
    )

    names = up.aggregate_array("GAUL2_NAME").getInfo()

    aliases = {
        "Prayagraj": ["Prayagraj", "Allahabad"],
        "Gautam Buddha Nagar": ["Gautambudhnagar", "Gautam Buddha Nagar"],
        "Kanpur Nagar": ["Kanpur Nagar", "Kanpur"],
    }

    possible_names = aliases.get(district, [district])

    matched_name = next(
        (name for name in possible_names if name in names),
        None
    )

    if not matched_name:
        candidates = [
            name for name in names
            if any(
                word in name.lower()
                for word in district.lower().replace("nagar", "").split()
            )
        ]

        raise ValueError(
            f"Could not find {district}. Possible matches: {candidates}"
        )

    feature = up.filter(
        ee.Filter.eq("GAUL2_NAME", matched_name)
    ).first()

    return ee.Feature(feature).geometry()





def mask_and_add_indices(image):
    """Mask clouds and calculate stable Sentinel-2 vegetation indices."""

    scl = image.select("SCL")

    clear = (
        scl.neq(0)
        .And(scl.neq(1))
        .And(scl.neq(3))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )

    # Convert Sentinel-2 surface reflectance to reflectance units.
    reflectance = (
        image.select(["B2", "B3", "B4", "B8"])
        .multiply(0.0001)
    )

    blue = reflectance.select("B2")
    green = reflectance.select("B3")
    red = reflectance.select("B4")
    nir = reflectance.select("B8")

    # NDVI
    ndvi = (
        nir.subtract(red)
        .divide(nir.add(red))
        .rename("NDVI")
    )

    # EVI with denominator stability protection.
    denominator = (
        nir.add(red.multiply(6))
        .subtract(blue.multiply(7.5))
        .add(1)
    )

    valid_evi = denominator.gt(0.1)

    evi = (
        nir.subtract(red)
        .multiply(2.5)
        .divide(denominator)
        .updateMask(valid_evi)
        .rename("EVI")
    )

    # NDWI (Green-NIR).
    ndwi = (
        green.subtract(nir)
        .divide(green.add(nir))
        .rename("NDWI")
    )

    return (
        image.addBands([ndvi, evi, ndwi])
        .updateMask(clear)
        .select(["NDVI", "EVI", "NDWI"])
        .copyProperties(image, ["system:time_start"])
    )


def monthly_district_summary(
    district: str,
    start_date: str,
    end_date: str,
    cloud_limit: int = 60,
) -> pd.DataFrame:
    """Compute monthly mean NDVI/EVI/NDWI over a district."""
    aoi = get_district_geometry(district)
    collection = (
        ee.ImageCollection(SENTINEL_COLLECTION)
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", cloud_limit))
        .map(mask_and_add_indices)
    )

    image_count = collection.size().getInfo()
    if image_count == 0:
        raise ValueError(
            "No Sentinel-2 scenes matched this district/date/cloud filter. "
            "Try a wider date range or a higher cloud threshold."
        )

    start = pd.Timestamp(start_date).to_period("M")
    end = pd.Timestamp(end_date).to_period("M")
    months = pd.period_range(start, end, freq="M")

    rows = []
    for month in months:
        month_start = month.start_time.strftime("%Y-%m-%d")
        month_end = (month + 1).start_time.strftime("%Y-%m-%d")
        monthly = collection.filterDate(month_start, month_end)
        count = monthly.size().getInfo()
        if count == 0:
            continue

        composite = monthly.median()
        stats = composite.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=aoi,
            scale=100,
            maxPixels=1e10,
            bestEffort=True,
        ).getInfo()

        rows.append({
            "month": str(month),
            "district": district,
            "scene_count": count,
            "NDVI": stats.get("NDVI"),
            "EVI": stats.get("EVI"),
            "NDWI": stats.get("NDWI"),
        })

    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("No monthly summaries could be calculated for this selection.")
    return result


def get_satellite_map_urls(
    district: str,
    start_date: str,
    end_date: str,
    cloud_limit: int = 60,
) -> dict:
    """Create real Sentinel-2 RGB, NDVI and NDWI map thumbnail URLs."""

    aoi = get_district_geometry(district)

    # Keep the original Sentinel-2 bands for map visualization.
    collection = (
        ee.ImageCollection(SENTINEL_COLLECTION)
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", cloud_limit))
    )

    def mask_clouds(image):
        scl = image.select("SCL")
        clear = (
            scl.neq(0)
            .And(scl.neq(1))
            .And(scl.neq(3))
            .And(scl.neq(8))
            .And(scl.neq(9))
            .And(scl.neq(10))
            .And(scl.neq(11))
        )
        return image.updateMask(clear)

    collection = collection.map(mask_clouds)

    count = collection.size().getInfo()
    if count == 0:
        raise ValueError("No satellite images found for this selection.")

    composite = collection.median().clip(aoi)

    # Calculate vegetation and water indices from the composite.
    reflectance = composite.select(
        ["B2", "B3", "B4", "B8"]
    ).multiply(0.0001)

    ndvi = reflectance.normalizedDifference(
        ["B8", "B4"]
    ).rename("NDVI")

    ndwi = reflectance.normalizedDifference(
        ["B3", "B8"]
    ).rename("NDWI")

    # Use the district boundary as the thumbnail region.
    region = aoi

    rgb_url = composite.getThumbURL({
        "bands": ["B4", "B3", "B2"],
        "min": 0,
        "max": 3000,
        "gamma": 1.2,
        "region": region,
        "dimensions": 700,
        "format": "png",
    })

    ndvi_url = ndvi.getThumbURL({
        "min": -0.2,
        "max": 0.8,
        "palette": ["#8c510a", "#f6e8c3", "#01665e"],
        "region": region,
        "dimensions": 700,
        "format": "png",
    })

    ndwi_url = ndwi.getThumbURL({
        "min": -0.5,
        "max": 0.5,
        "palette": ["#a6611a", "#f5f5f5", "#018571"],
        "region": region,
        "dimensions": 700,
        "format": "png",
    })

    return {
        "true_color": rgb_url,
        "ndvi": ndvi_url,
        "ndwi": ndwi_url,
        "scene_count": count,
    }

