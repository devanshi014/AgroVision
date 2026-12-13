
from datetime import date
from pathlib import Path

import streamlit as st
import plotly.graph_objects as go

from config.settings import (
    UP_DISTRICTS,
    DEFAULT_START_DATE,
    DEFAULT_END_DATE,
)

from src.gee_pipeline import (
    initialize_gee,
    monthly_district_summary,
    get_satellite_map_urls,
)

from src.feature_pipeline import (
    build_integrated_dataset,
    save_integrated_dataset,
)

from src.eda_pipeline import (
    load_integrated_dataset,
    vegetation_trends,
    weather_trends,
    correlation_analysis,
    data_quality_report,
    district_comparison,
    yearly_vegetation_trends,
    weather_vegetation_relationship,
)

from src.anomaly_visualization import (
    load_anomaly_results,
    anomaly_by_district,
    vegetation_rainfall_scatter,
    anomaly_score_chart,
    ndvi_anomaly_timeline,
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AgroVision",
    page_icon="🌱",
    layout="wide",
)

st.title("🌱 AgroVision")
st.subheader("Satellite-Based Crop & Vegetation Intelligence")

st.caption(
    "Satellite Remote Sensing | Weather Analytics | "
    "Geospatial Data Science | Anomaly Detection"
)


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.header("Study area")

    district = st.selectbox(
        "Uttar Pradesh district",
        UP_DISTRICTS,
        index=UP_DISTRICTS.index("Prayagraj"),
    )

    start_date = st.date_input(
        "Start date",
        value=date.fromisoformat(DEFAULT_START_DATE),
    )

    end_date = st.date_input(
        "End date",
        value=date.fromisoformat(DEFAULT_END_DATE),
    )

    cloud_limit = st.slider(
        "Maximum scene cloud cover (%)",
        0,
        100,
        60,
    )

    run = st.button(
        "Run AgroVision Analysis",
        type="primary",
        use_container_width=True,
    )


# ==================================================
# PROJECT INFORMATION
# ==================================================

st.info(
    "AgroVision combines Sentinel-2 satellite indicators "
    "with historical weather observations to monitor "
    "vegetation and environmental conditions. Its anomaly "
    "detection identifies statistically unusual observations. "
    "These indicators do not independently diagnose crop disease, "
    "establish drought, or predict agricultural yield."
)


# ==================================================
# ANALYSIS
# ==================================================

if run:

    if start_date >= end_date:

        st.error("End date must be later than start date.")

    else:

        try:

            start = start_date.isoformat()
            end = end_date.isoformat()

            # --------------------------------------
            # DATA COLLECTION
            # --------------------------------------

            with st.spinner(
                "Collecting satellite and historical weather data..."
            ):

                initialize_gee()

                satellite_df = monthly_district_summary(
                    district,
                    start,
                    end,
                    cloud_limit,
                )

                maps = get_satellite_map_urls(
                    district,
                    start,
                    end,
                    cloud_limit,
                )

                integrated_df = build_integrated_dataset(
                    district,
                    start,
                    end,
                    cloud_limit,
                )

            if satellite_df.empty or integrated_df.empty:
                st.warning(
                    "No data was returned for this district "
                    "and date range. Try another period."
                )
                st.stop()

            st.success(
                f"Analysis completed successfully for {district}!"
            )

            # --------------------------------------
            # OVERVIEW METRICS
            # --------------------------------------

            st.header("📊 Selected district overview")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Average NDVI",
                f"{satellite_df['NDVI'].mean():.3f}",
            )

            c2.metric(
                "Average EVI",
                f"{satellite_df['EVI'].mean():.3f}",
            )

            c3.metric(
                "Satellite scenes",
                int(satellite_df["scene_count"].sum()),
            )

            c4.metric(
                "Monthly records",
                len(integrated_df),
            )

            # --------------------------------------
            # SATELLITE MAPS
            # --------------------------------------

            st.divider()

            st.header("🛰️ Satellite imagery and vegetation maps")

            st.caption(
                f"District: {district} | "
                f"Period: {start} to {end} | "
                f"Composite scenes: {maps['scene_count']}"
            )

            tab1, tab2, tab3 = st.tabs(
                [
                    "True-colour image",
                    "NDVI vegetation map",
                    "NDWI water index map",
                ]
            )

            with tab1:

                st.subheader("Sentinel-2 true-colour composite")

                st.image(
                    maps["true_color"],
                    caption="Sentinel-2 RGB composite (B4, B3, B2)",
                    use_container_width=True,
                )

                st.write(
                    "Natural-colour representation of the selected "
                    "district using red, green and blue satellite bands."
                )

            with tab2:

                st.subheader(
                    "Normalized Difference Vegetation Index"
                )

                st.image(
                    maps["ndvi"],
                    caption="NDVI composite",
                    use_container_width=True,
                )

                st.write(
                    "NDVI indicates relative vegetation greenness "
                    "using near-infrared and red reflectance."
                )

            with tab3:

                st.subheader("Normalized Difference Water Index")

                st.image(
                    maps["ndwi"],
                    caption="NDWI composite",
                    use_container_width=True,
                )

                st.write(
                    "This NDWI variant uses green and near-infrared "
                    "reflectance to indicate relative surface-water "
                    "and vegetation-water conditions."
                )

            # --------------------------------------
            # SELECTED DISTRICT VEGETATION
            # --------------------------------------

            st.divider()

            st.header("🌿 Selected district vegetation analysis")

            vegetation_fig = vegetation_trends(satellite_df)

            vegetation_fig.update_layout(
                xaxis_title="Month",
                yaxis_title="Index value",
                hovermode="x unified",
            )

            st.plotly_chart(
                vegetation_fig,
                use_container_width=True,
            )

            # --------------------------------------
            # SELECTED DISTRICT WEATHER
            # --------------------------------------

            st.divider()

            st.header("🌦️ Selected district weather analysis")

            weather_fig = weather_trends(integrated_df)

            weather_fig.update_layout(
                xaxis_title="Month",
                hovermode="x unified",
            )

            st.plotly_chart(
                weather_fig,
                use_container_width=True,
            )

            st.caption(
                "Weather values are retrieved at district-centre "
                "coordinates. They represent point observations, "
                "not a district-wide spatial average."
            )

            # --------------------------------------
            # DATA QUALITY
            # --------------------------------------

            st.divider()

            st.header("🧪 Selected district data quality")

            report = data_quality_report(integrated_df)

            q1, q2, q3, q4 = st.columns(4)

            q1.metric("Records", report["rows"])
            q2.metric("Features", report["columns"])
            q3.metric("Missing values", report["missing_values"])
            q4.metric("Duplicate rows", report["duplicate_rows"])

            with st.expander("View numerical summary"):

                st.dataframe(
                    report["numeric_summary"],
                    use_container_width=True,
                )

            # --------------------------------------
            # SAVE SELECTED DISTRICT DATASET
            # --------------------------------------

            saved_path = save_integrated_dataset(
                integrated_df,
                district,
            )

            st.caption(
                f"Selected district dataset saved locally: {saved_path}"
            )

            # --------------------------------------
            # SELECTED DISTRICT CSV DOWNLOAD
            # --------------------------------------

            csv_data = integrated_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "📥 Download selected district dataset",
                data=csv_data,
                file_name=(
                    f"agrovision_{district.lower().replace(' ', '_')}"
                    f"_integrated.csv"
                ),
                mime="text/csv",
            )

            # ==================================================
            # STATEWIDE HISTORICAL ANALYTICS
            # ==================================================

            st.divider()

            st.header("🇮🇳 Uttar Pradesh statewide analytics")

            statewide_path = Path(
                "data/processed/up_integrated_dataset.csv"
            )

            if not statewide_path.exists():

                st.warning(
                    "The statewide historical dataset was not found. "
                    "Run the batch pipeline first."
                )

            else:

                statewide_df = load_integrated_dataset(
                    str(statewide_path)
                )

                st.caption(
                    f"Historical dataset: {len(statewide_df)} records | "
                    f"{statewide_df['district'].nunique()} districts | "
                    f"{statewide_df['year'].nunique()} years"
                )

                # ----------------------------------
                # STATEWIDE METRICS
                # ----------------------------------

                s1, s2, s3, s4 = st.columns(4)

                s1.metric(
                    "Districts",
                    statewide_df["district"].nunique(),
                )

                s2.metric(
                    "Historical records",
                    len(statewide_df),
                )

                s3.metric(
                    "First year",
                    int(statewide_df["year"].min()),
                )

                s4.metric(
                    "Latest year",
                    int(statewide_df["year"].max()),
                )

                # ----------------------------------
                # DISTRICT COMPARISON
                # ----------------------------------

                st.subheader(
                    "1. District-wise vegetation comparison"
                )

                district_fig = district_comparison(
                    statewide_df
                )

                district_fig.update_layout(
                    xaxis_title="District",
                    yaxis_title="Mean vegetation index",
                    xaxis_tickangle=-45,
                )

                st.plotly_chart(
                    district_fig,
                    use_container_width=True,
                )

                st.caption(
                    "District averages combine the available "
                    "June–September observations across 2021–2024. "
                    "They are descriptive seasonal averages."
                )

                # ----------------------------------
                # YEARLY TRENDS
                # ----------------------------------

                st.subheader(
                    "2. Year-wise vegetation trends"
                )

                yearly_fig = yearly_vegetation_trends(
                    statewide_df
                )

                st.plotly_chart(
                    yearly_fig,
                    use_container_width=True,
                )

                # ----------------------------------
                # STATEWIDE MONTHLY VEGETATION
                # ----------------------------------

                st.subheader(
                    "3. Statewide monthly vegetation trends"
                )

                statewide_vegetation_fig = vegetation_trends(
                    statewide_df
                )

                statewide_vegetation_fig.update_layout(
                    hovermode="x unified",
                )

                st.plotly_chart(
                    statewide_vegetation_fig,
                    use_container_width=True,
                )

                # ----------------------------------
                # STATEWIDE WEATHER
                # ----------------------------------

                st.subheader(
                    "4. Statewide monthly weather trends"
                )

                statewide_weather_fig = weather_trends(
                    statewide_df
                )

                statewide_weather_fig.update_layout(
                    hovermode="x unified",
                )

                st.plotly_chart(
                    statewide_weather_fig,
                    use_container_width=True,
                )

                st.caption(
                    "Statewide weather trends average the available "
                    "district-centre weather observations. They are "
                    "not area-weighted spatial estimates."
                )

                # ----------------------------------
                # WEATHER-VEGETATION RELATIONSHIP
                # ----------------------------------

                st.subheader(
                    "5. Precipitation and vegetation relationship"
                )

                relationship_fig = (
                    weather_vegetation_relationship(statewide_df)
                )

                st.plotly_chart(
                    relationship_fig,
                    use_container_width=True,
                )

                st.caption(
                    "Each point represents one district-month record. "
                    "The scatter plot is exploratory and does not "
                    "establish that precipitation causes NDVI changes."
                )

                # ----------------------------------
                # STATEWIDE CORRELATION
                # ----------------------------------

                st.subheader(
                    "6. Statewide environmental correlation analysis"
                )

                correlation_df = correlation_analysis(
                    statewide_df
                )

                fig_corr = go.Figure(
                    data=go.Heatmap(
                        z=correlation_df.values,
                        x=correlation_df.columns,
                        y=correlation_df.index,
                        colorscale="RdBu",
                        zmin=-1,
                        zmax=1,
                        text=correlation_df.round(2).values,
                        texttemplate="%{text}",
                        colorbar=dict(title="Correlation"),
                    )
                )

                fig_corr.update_layout(
                    title="Correlation matrix of environmental features",
                    height=650,
                    xaxis_title="Features",
                    yaxis_title="Features",
                )

                st.plotly_chart(
                    fig_corr,
                    use_container_width=True,
                )

                st.warning(
                    "These correlations are exploratory. Seasonal "
                    "patterns, district differences, repeated "
                    "observations and satellite scene availability "
                    "may influence the results. Correlation does not "
                    "establish causation."
                )

                # ----------------------------------
                # STATEWIDE DATA TABLE
                # ----------------------------------

                with st.expander(
                    "View statewide historical dataset"
                ):

                    st.dataframe(
                        statewide_df,
                        use_container_width=True,
                    )

                    statewide_csv = statewide_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download statewide dataset",
                        data=statewide_csv,
                        file_name="agrovision_up_historical_dataset.csv",
                        mime="text/csv",
                    )

            # ==================================================
            # ANOMALY DETECTION ANALYTICS
            # ==================================================

            st.divider()

            st.header(
                "🔎 Potential Vegetation and Weather Anomalies"
            )

            anomaly_path = Path(
                "data/processed/anomaly_analysis/"
                "up_anomaly_results.csv"
            )

            if not anomaly_path.exists():

                st.warning(
                    "Anomaly results are not available. "
                    "Run python -m src.anomaly_analysis first."
                )

            else:

                anomaly_df = load_anomaly_results()

                anomalies = anomaly_df[
                    anomaly_df["is_anomaly"] == True
                ].copy()

                total_records = len(anomaly_df)
                anomaly_count = len(anomalies)

                anomaly_percentage = (
                    anomaly_count / total_records * 100
                    if total_records > 0
                    else 0
                )

                # ----------------------------------
                # ANOMALY SUMMARY
                # ----------------------------------

                st.subheader("Anomaly detection overview")

                a1, a2, a3, a4 = st.columns(4)

                a1.metric(
                    "Total observations",
                    total_records,
                )

                a2.metric(
                    "Potential anomalies",
                    anomaly_count,
                )

                a3.metric(
                    "Potential anomaly percentage",
                    f"{anomaly_percentage:.2f}%",
                )

                a4.metric(
                    "Districts with flagged observations",
                    anomalies["district"].nunique(),
                )

                st.caption(
                    "Isolation Forest identifies statistically unusual "
                    "combinations of vegetation and weather features. "
                    "These flags are not verified crop-stress diagnoses."
                )

                # ----------------------------------
                # DISTRICT ANOMALIES
                # ----------------------------------

                st.subheader(
                    "7. Potential anomalies by district"
                )

                district_anomaly_fig = anomaly_by_district(
                    anomaly_df
                )

                st.plotly_chart(
                    district_anomaly_fig,
                    use_container_width=True,
                )

                # ----------------------------------
                # RAINFALL AND NDVI
                # ----------------------------------

                st.subheader(
                    "8. Vegetation versus rainfall"
                )

                rainfall_ndvi_fig = vegetation_rainfall_scatter(
                    anomaly_df
                )

                st.plotly_chart(
                    rainfall_ndvi_fig,
                    use_container_width=True,
                )

                st.caption(
                    "Highlighted observations are potential anomalies. "
                    "This relationship is exploratory and does not "
                    "establish causation."
                )

                # ----------------------------------
                # ANOMALY SCORES
                # ----------------------------------

                st.subheader(
                    "9. Most unusual observations"
                )

                anomaly_score_fig = anomaly_score_chart(
                    anomaly_df
                )

                st.plotly_chart(
                    anomaly_score_fig,
                    use_container_width=True,
                )

                # ----------------------------------
                # NDVI TIMELINE
                # ----------------------------------

                st.subheader(
                    "10. NDVI observations over time"
                )

                ndvi_timeline_fig = ndvi_anomaly_timeline(
                    anomaly_df
                )

                st.plotly_chart(
                    ndvi_timeline_fig,
                    use_container_width=True,
                )

                # ----------------------------------
                # FLAGGED RECORDS
                # ----------------------------------

                st.subheader(
                    "11. Potential anomaly records"
                )

                if anomalies.empty:

                    st.info(
                        "No potential anomalies were detected."
                    )

                else:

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

                    st.dataframe(
                        anomalies[display_columns].sort_values(
                            "anomaly_score",
                            ascending=False,
                        ),
                        use_container_width=True,
                    )

                # ----------------------------------
                # ANOMALY CSV DOWNLOADS
                # ----------------------------------

                anomaly_csv = anomaly_df.to_csv(
                    index=False
                ).encode("utf-8")

                flagged_csv = anomalies.to_csv(
                    index=False
                ).encode("utf-8")

                d1, d2 = st.columns(2)

                with d1:

                    st.download_button(
                        "Download complete anomaly results",
                        data=anomaly_csv,
                        file_name="agrovision_anomaly_results.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

                with d2:

                    st.download_button(
                        "Download flagged observations",
                        data=flagged_csv,
                        file_name="agrovision_potential_anomalies.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

        except Exception as exc:

            st.error(
                f"AgroVision analysis failed: {exc}"
            )

            st.caption(
                "Check Earth Engine authentication, project "
                "configuration, district name, date range, "
                "and Open-Meteo connectivity."
            )


# ==================================================
# INITIAL SCREEN
# ==================================================

else:

    st.header("Your environmental intelligence dashboard")

    st.markdown(
        """
        Select a district and date range from the sidebar,
        then click **Run AgroVision Analysis**.

        ### Satellite intelligence
        - Sentinel-2 true-colour imagery
        - NDVI vegetation maps
        - NDWI water index maps
        - Monthly vegetation indicators

        ### Weather intelligence
        - Historical temperature
        - Monthly precipitation
        - Reference evapotranspiration (ET0)
        - Maximum wind speed

        ### Statewide data science and analytics
        - 15-district historical comparison
        - Year-wise vegetation trends
        - Monthly vegetation and weather patterns
        - Precipitation and NDVI exploration
        - Environmental correlation heatmap
        - Dataset quality report
        - Downloadable historical dataset

        ### Machine learning and anomaly intelligence
        - Isolation Forest anomaly detection
        - District-wise anomaly comparison
        - Vegetation and rainfall relationship
        - Potential anomaly identification
        - Downloadable anomaly reports

        ### Future development
        - Crop-stress modelling using validated labels
        - Random Forest modelling
        - Explainable AI using SHAP
        - Geospatial district-level analytics
        """
    )

    st.divider()

    st.subheader("AgroVision development pipeline")

    stages = [
        ("01", "Satellite data acquisition", "Completed"),
        ("02", "Weather data acquisition", "Completed"),
        ("03", "Feature integration", "Completed"),
        ("04", "Exploratory data analysis", "Completed"),
        ("05", "Feature engineering", "Completed"),
        ("06", "Isolation Forest anomaly detection", "Completed"),
        ("07", "Anomaly visualization", "Completed"),
        ("08", "Supervised ML with validated labels", "Upcoming"),
        ("09", "Explainable AI", "Upcoming"),
    ]

    for number, name, status in stages:

        col1, col2, col3 = st.columns([1, 5, 2])

        col1.write(f"**{number}**")
        col2.write(name)
        col3.write(status)
