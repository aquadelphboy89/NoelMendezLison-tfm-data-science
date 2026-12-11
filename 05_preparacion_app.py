from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "bicing_bcn_horaria_limpia.parquet"
MODEL_DIR = BASE_DIR / "models"
OUT_PROCESSED = BASE_DIR / "data" / "processed" / "app_demo_data.parquet"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
TARGET_COL = "target_bicis_t_plus_1h"

FEATURE_COLS = [
    "bicis_disp",
    "anclajes_libres",
    "n_lecturas",
    "bicis_mecanicas",
    "bicis_electricas",
    "temperature_2m",
    "precipitation",
    "rain",
    "wind_speed_10m",
    "relative_humidity_2m",
    "bicis_lag_1h",
    "bicis_lag_2h",
    "bicis_lag_24h",
    "delta_bicis_1h",
    "hora",
    "dia_semana",
    "es_fin_de_semana",
]


def obtener_info_estaciones() -> pd.DataFrame:
    url = "https://api.bsmsa.eu/ext/api/bsms/gbfs/v2/es/station_information"
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        stations = resp.json()["data"]["stations"]
        rows = []
        for s in stations:
            rows.append({
                "station_id": int(s["station_id"]),
                "nombre_estacion": s.get("name", f"Estación {s['station_id']}"),
                "lat": float(s["lat"]),
                "lon": float(s["lon"]),
                "capacidad_api": float(s["capacity"]) if s.get("capacity") else np.nan,
            })
        return pd.DataFrame(rows)
    except Exception as e:
        print(f"Aviso: no se pudo descargar station_information ({e}). Se usará capacidad estimada.")
        return pd.DataFrame(columns=["station_id", "nombre_estacion", "lat", "lon", "capacidad_api"])


print("1. Cargando dataset limpio...")
t0 = time.time()
cols = list(dict.fromkeys(["station_id", "timestamp", TARGET_COL] + FEATURE_COLS))
df = pd.read_parquet(DATA_PATH, columns=cols)
df = df.sort_values("timestamp").dropna(subset=[TARGET_COL] + FEATURE_COLS).reset_index(drop=True)
print(f"Cargado en {time.time() - t0:.1f}s ({len(df):,} filas).")

tz = df["timestamp"].dt.tz
corte_2025 = pd.Timestamp("2025-01-01 00:00:00", tz=tz)
corte_2026 = pd.Timestamp("2026-01-01 00:00:00", tz=tz)

train_df = df[df["timestamp"] < corte_2025]
test_df = df[df["timestamp"] >= corte_2026].copy()

print("2. Entrenando RandomForest para la app...")
t1 = time.time()
modelo = RandomForestRegressor(
    n_estimators=30,
    max_depth=12,
    max_samples=0.25,
    n_jobs=-1,
    random_state=42,
)
modelo.fit(train_df[FEATURE_COLS], train_df[TARGET_COL].to_numpy(dtype=np.float64))
print(f"Modelo entrenado en {time.time() - t1:.1f}s.")

pred_test = np.clip(modelo.predict(test_df[FEATURE_COLS]), 0.0, None)
y_test = test_df[TARGET_COL].to_numpy(dtype=np.float64)
print(
    f"Métricas Test (2026) -> MAE: {mean_absolute_error(y_test, pred_test):.4f} | "
    f"RMSE: {np.sqrt(mean_squared_error(y_test, pred_test)):.4f} | "
    f"R2: {r2_score(y_test, pred_test):.4f}"
)

joblib.dump(modelo, MODEL_DIR / "modelo_bicing.joblib")
print(f"Modelo guardado en: {MODEL_DIR / 'modelo_bicing.joblib'}")

print("3. Cruzando información de estaciones...")
cap_historica = (
    df.groupby("station_id", as_index=False)
    .agg(cap_est=("bicis_disp", lambda s: float(np.nanmax(s))))
)
cap_total_hist = (
    df.assign(total_slot=df["bicis_disp"] + df["anclajes_libres"])
    .groupby("station_id", as_index=False)
    .agg(cap_slots=("total_slot", lambda s: float(np.nanpercentile(s, 95))))
)

info_est = obtener_info_estaciones()
demo = test_df.merge(cap_total_hist, on="station_id", how="left").merge(cap_historica, on="station_id", how="left")
if not info_est.empty:
    demo = demo.merge(info_est, on="station_id", how="left")
else:
    demo["nombre_estacion"] = np.nan
    demo["lat"] = np.nan
    demo["lon"] = np.nan
    demo["capacidad_api"] = np.nan

demo["capacidad"] = (
    demo["capacidad_api"]
    .fillna(demo["cap_slots"])
    .fillna(demo["cap_est"])
    .clip(lower=1.0)
)
demo["nombre_estacion"] = demo["nombre_estacion"].fillna(
    "Estación " + demo["station_id"].astype(str)
)
demo = demo.drop(columns=["capacidad_api", "cap_slots", "cap_est"])

demo.to_parquet(OUT_PROCESSED, index=False)
print(f"Datos de demo guardados en: {OUT_PROCESSED} ({len(demo):,} filas)")