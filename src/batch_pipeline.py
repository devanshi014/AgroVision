
"""Multi-district, multi-year AgroVision data collection."""

from pathlib import Path

import pandas as pd

from config.settings import UP_DISTRICTS
from src.feature_pipeline import build_integrated_dataset


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

START_YEAR = 2021
END_YEAR = 2024

SEASON_START = "06-01"
SEASON_END = "10-01"

CLOUD_LIMIT = 60

OUTPUT_DIR = Path("data/processed")
PARTS_DIR = OUTPUT_DIR / "batch_parts"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PARTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_part_path(district: str, year: int) -> Path:
    """Return the checkpoint path for one district and year."""

    slug = district.lower().replace(" ", "_")

    return PARTS_DIR / f"{slug}_{year}.csv"


def update_combined_dataset():
    """Combine all successfully collected checkpoint files."""

    files = sorted(PARTS_DIR.glob("*.csv"))

    if not files:
        print("No successful data files available yet.")
        return

    frames = [pd.read_csv(file) for file in files]

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    combined = combined.drop_duplicates(
        subset=["district", "month"]
    )

    combined = combined.sort_values(
        ["district", "month"]
    ).reset_index(drop=True)

    output_path = OUTPUT_DIR / "up_integrated_dataset.csv"

    combined.to_csv(
        output_path,
        index=False,
    )

    print(f"\nCombined dataset saved: {output_path}")
    print(f"Total records: {len(combined)}")
    print(f"Total districts: {combined['district'].nunique()}")


# --------------------------------------------------
# MAIN DATA COLLECTION PIPELINE
# --------------------------------------------------

def collect_multi_district_data():
    """Collect monthly satellite and weather data."""

    successful = 0
    skipped = 0
    failed = 0

    error_log = OUTPUT_DIR / "batch_errors.txt"

    print("=" * 60)
    print("AGROVISION MULTI-DISTRICT DATA COLLECTION")
    print("=" * 60)

    print(f"Districts: {len(UP_DISTRICTS)}")
    print(f"Years: {START_YEAR}-{END_YEAR}")
    print("Season: June to September")
    print("=" * 60)

    for district in UP_DISTRICTS:

        print(f"\n\nPROCESSING DISTRICT: {district}")

        for year in range(START_YEAR, END_YEAR + 1):

            output_file = get_part_path(district, year)

            # Resume support: do not repeat successful work.
            if output_file.exists():

                print(
                    f"SKIPPED: {district}, {year} "
                    "(checkpoint already exists)"
                )

                skipped += 1
                continue

            start_date = f"{year}-{SEASON_START}"
            end_date = f"{year}-{SEASON_END}"

            print(
                f"\nFetching {district}: "
                f"{start_date} to {end_date}"
            )

            try:

                df = build_integrated_dataset(
                    district=district,
                    start_date=start_date,
                    end_date=end_date,
                    cloud_limit=CLOUD_LIMIT,
                )

                if df.empty:
                    raise ValueError("Empty integrated dataset.")

                # Save this district-year checkpoint.
                df.to_csv(
                    output_file,
                    index=False,
                )

                successful += 1

                print(
                    f"SUCCESS: {district}, {year} | "
                    f"{len(df)} monthly records"
                )

                # Refresh combined dataset after every success.
                update_combined_dataset()

            except Exception as exc:

                failed += 1

                message = (
                    f"{district}, {year}: {type(exc).__name__}: {exc}"
                )

                print(f"FAILED: {message}")

                with open(
                    error_log,
                    "a",
                    encoding="utf-8",
                ) as file:

                    file.write(message + "\n")

    # Final combined dataset.
    update_combined_dataset()

    print("\n" + "=" * 60)
    print("DATA COLLECTION SUMMARY")
    print("=" * 60)

    print(f"Successful district-years: {successful}")
    print(f"Skipped existing checkpoints: {skipped}")
    print(f"Failed district-years: {failed}")

    print("\nCheck data/processed for generated datasets.")


if __name__ == "__main__":
    collect_multi_district_data()
