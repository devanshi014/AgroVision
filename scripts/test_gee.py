from src.gee_pipeline import initialize_gee, get_district_geometry

if __name__ == "__main__":
    initialize_gee()
    geometry = get_district_geometry("Prayagraj")
    print("Earth Engine connection: OK")
    print("Prayagraj boundary lookup: OK")
    print("Geometry area (sq. km):", round(geometry.area().divide(1_000_000).getInfo(), 2))
