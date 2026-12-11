from pathlib import Path
import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
DEMO_PATH = BASE_DIR / "data" / "processed" / "app_demo_data.parquet"

URLS_ESTACIONES = [
    "https://barcelona.publicbikesystem.net/ube/gbfs/v1/en/station_information",
    "https://barcelona.publicbikesystem.net/ube/gbfs/v1/es/station_information",
    "https://opendata-ajuntament.barcelona.cat/data/dataset/informacio-estacions-bicing/resource/f60e9291-5aaa-417d-9b91-612a9de800aa/download",
]

info_df = pd.DataFrame()
for url in URLS_ESTACIONES:
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        data = r.json()
        stations = data["data"]["stations"] if "data" in data else data
        rows = []
        for s in stations:
            rows.append({
                "station_id": int(s["station_id"]),
                "nombre_real": str(s.get("name", f"Estación {s['station_id']}")),
                "lat_real": float(s["lat"]),
                "lon_real": float(s["lon"]),
                "cap_real": float(s["capacity"]) if s.get("capacity") else np.nan,
            })
        info_df = pd.DataFrame(rows).drop_duplicates("station_id")
        print(f"Descargadas {len(info_df)} estaciones desde: {url}")
        break
    except Exception as e:
        print(f"Fallo en {url}: {e}")

if info_df.empty:
    raise RuntimeError("No se pudo descargar el catálogo de estaciones desde ninguna URL.")

demo = pd.read_parquet(DEMO_PATH)
demo = demo.merge(info_df, on="station_id", how="left")

demo["nombre_estacion"] = demo["nombre_real"].fillna(demo["nombre_estacion"])
demo["lat"] = demo["lat_real"].fillna(demo["lat"])
demo["lon"] = demo["lon_real"].fillna(demo["lon"])
demo["capacidad"] = demo["cap_real"].fillna(demo["capacidad"]).clip(lower=1.0)

demo = demo.drop(columns=["nombre_real", "lat_real", "lon_real", "cap_real"])
demo.to_parquet(DEMO_PATH, index=False)
print(f"Actualizado {DEMO_PATH} | Estaciones con coordenadas: {demo['lat'].notna().mean()*100:.1f}%")