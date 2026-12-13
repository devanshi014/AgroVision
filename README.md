# AgroVision — Satellite-Based Crop Intelligence

AgroVision is a geospatial analytics and machine-learning project for monitoring vegetation conditions using Sentinel-2 imagery and weather data.

## Current milestone
Phase 1: project scaffold + Google Earth Engine (GEE) connection + district-level Sentinel-2 vegetation-index time series.

> Important: NDVI/EVI describe vegetation conditions. They do not, by themselves, diagnose crop disease, prove drought, or identify a crop. Any supervised stress classifier will require defensible ground-truth labels.

## Stack
- Python, Pandas, NumPy
- Google Earth Engine Python API
- Sentinel-2 Level-2A Harmonized Surface Reflectance
- Streamlit, Plotly
- Later: scikit-learn, XGBoost, SHAP, GeoPandas

## Setup (Windows PowerShell)

```powershell
# 1. Create and activate a virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Authenticate Earth Engine (browser sign-in)
earthengine authenticate

# 4. Set your Google Cloud project ID for this terminal session
$env:EE_PROJECT = "YOUR_GOOGLE_CLOUD_PROJECT_ID"

# 5. Test the connection
python scripts/test_gee.py

# 6. Launch the app
streamlit run app.py
```

You need an Earth Engine-enabled Google Cloud project. Follow Google's official registration and setup instructions:
https://developers.google.com/earth-engine/guides/access

## Current pilot
The app starts with a short list of Uttar Pradesh districts. Select the district and date range after setting up GEE. District boundary lookup uses the FAO GAUL 2015 level-2 collection; names/coverage should be checked before interpreting results.

## Data methodology
- Source: `COPERNICUS/S2_SR_HARMONIZED`
- Cloud/shadow masking: Sentinel-2 Scene Classification Layer (SCL)
- NDVI: (B8 - B4) / (B8 + B4)
- EVI: 2.5 * (B8 - B4) / (B8 + 6*B4 - 7.5*B2 + 1)
- NDWI (McFeeters): (B3 - B8) / (B3 + B8)
- The first milestone produces district-level mean index summaries by month.

## Repository structure
```text
AgroVision/
├── app.py
├── requirements.txt
├── .gitignore
├── config/
│   └── settings.py
├── src/
│   ├── __init__.py
│   └── gee_pipeline.py
└── scripts/
    └── test_gee.py
```

## Next milestones
1. Validate imagery coverage and cloud masking for the selected pilot district.
2. Export and inspect a clean monthly feature table.
3. Add weather covariates and seasonal comparisons.
4. Define a labelled target before training any crop-stress model.
5. Evaluate ML with spatial/temporal holdouts to reduce leakage.
