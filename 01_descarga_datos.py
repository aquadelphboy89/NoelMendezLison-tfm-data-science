# ==============================================================================
# 1. CONFIGURAR RUTAS RELATIVAS AL REPOSITORIO CLONADO EN VISUAL STUDIO
# ==============================================================================
from pathlib import Path
import gc
import re
import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Incluye antiguos (*_ESTACIONS.csv) y transición (*_BICING2_STAT.csv)
PATRONES_ARCHIVOS = ("*_ESTACIONS.csv", "*_BICING2_STAT.csv")
RUTA_INFO_CSV = RAW_DIR / "informacio_estacions.csv"  # opcional
RUTA_SALIDA_PARQUET = PROCESSED_DIR / "bicing_bcn_horaria_limpia.parquet"


def clave_cronologica(ruta: Path) -> tuple[int, int, int, str]:
    """Ordena por (año, mes, prioridad_fuente, nombre)."""
    m = re.match(
        r"^(\d{4})_(\d{2})_.*_(BICING_ESTACIONS|BICING2_STAT|BicingNou_ESTACIONS)\.csv$",
        ruta.name,
        re.IGNORECASE,
    )
    if m:
        anio = int(m.group(1))
        mes = int(m.group(2))
        tipo = m.group(3).lower()
        if "bicingnou" in tipo:
            prio = 2
        elif "bicing2" in tipo:
            prio = 1
        else:
            prio = 0
        return (anio, mes, prio, ruta.name.lower())
    return (9999, 99, 0, ruta.name.lower())


def cargar_y_agregar_csv(ruta_csv: Path) -> pd.DataFrame:
    """Lee un CSV mensual (antiguo, BICING2_STAT o BicingNou) y devuelve agregado horario."""
    df_mes = pd.read_csv(
        ruta_csv,
        sep=None,
        engine="python",
        on_bad_lines="warn",
    )

    renombres = {
        "id": "station_id",
        "updateTime": "last_reported",
        "timestamp": "last_reported",
        "bikes": "num_bikes_available",
        "bikes_available": "num_bikes_available",
        "slots": "num_docks_available",
        "docks_available": "num_docks_available",
    }
    df_mes = df_mes.rename(columns={k: v for k, v in renombres.items() if k in df_mes.columns})

    for col in ["station_id", "last_reported", "num_bikes_available", "num_docks_available"]:
        if col not in df_mes.columns:
            raise ValueError(
                f"En '{ruta_csv.name}' falta la columna '{col}'. "
                f"Columnas halladas: {list(df_mes.columns)}"
            )

    if "status" in df_mes.columns:
        df_mes = df_mes[df_mes["status"].astype(str).str.upper() == "IN_SERVICE"].copy()

    serie_tiempo = df_mes["last_reported"]
    if pd.api.types.is_numeric_dtype(serie_tiempo):
        dt_utc = pd.to_datetime(serie_tiempo, unit="s", utc=True, errors="coerce")
    else:
        dt_utc = pd.to_datetime(serie_tiempo, utc=True, errors="coerce")


    df_mes["timestamp"] = dt_utc.dt.floor("h").dt.tz_convert("Europe/Madrid")
    df_mes["station_id"] = pd.to_numeric(df_mes["station_id"], errors="coerce")
    df_mes["num_bikes_available"] = pd.to_numeric(df_mes["num_bikes_available"], errors="coerce")
    df_mes["num_docks_available"] = pd.to_numeric(df_mes["num_docks_available"], errors="coerce")

    df_mes = df_mes.dropna(
        subset=["station_id", "timestamp", "num_bikes_available", "num_docks_available"]
    ).copy()
    df_mes["station_id"] = df_mes["station_id"].astype("int32")

    # Si existen columnas de mecánicas y eléctricas (BICING2_STAT y BicingNou), las agregamos también
    col_mec = "num_bikes_available_types.mechanical"
    col_ebike = "num_bikes_available_types.ebike"
    tiene_tipos = (col_mec in df_mes.columns) and (col_ebike in df_mes.columns)

    if tiene_tipos:
        df_mes[col_mec] = pd.to_numeric(df_mes[col_mec], errors="coerce")
        df_mes[col_ebike] = pd.to_numeric(df_mes[col_ebike], errors="coerce")
        agregado = df_mes.groupby(["station_id", "timestamp"], as_index=False).agg(
            bicis_disp=("num_bikes_available", "mean"),
            bicis_mecanicas=(col_mec, "mean"),
            bicis_electricas=(col_ebike, "mean"),
            anclajes_libres=("num_docks_available", "mean"),
            n_lecturas=("timestamp", "count"),
        )
        agregado["bicis_mecanicas"] = agregado["bicis_mecanicas"].round(2).astype("float32")
        agregado["bicis_electricas"] = agregado["bicis_electricas"].round(2).astype("float32")
    else:
        agregado = df_mes.groupby(["station_id", "timestamp"], as_index=False).agg(
            bicis_disp=("num_bikes_available", "mean"),
            anclajes_libres=("num_docks_available", "mean"),
            n_lecturas=("timestamp", "count"),
        )
        agregado["bicis_mecanicas"] = np.nan
        agregado["bicis_electricas"] = np.nan
        agregado["bicis_mecanicas"] = agregado["bicis_mecanicas"].astype("float32")
        agregado["bicis_electricas"] = agregado["bicis_electricas"].astype("float32")

    agregado["bicis_disp"] = agregado["bicis_disp"].round(2).astype("float32")
    agregado["anclajes_libres"] = agregado["anclajes_libres"].round(2).astype("float32")
    agregado["n_lecturas"] = agregado["n_lecturas"].astype("int32")

    del df_mes
    gc.collect()
    return agregado


# ==============================================================================
# 2. CARGAR Y AGREGAR POR HORA TODOS LOS CSV DE BICING
# ==============================================================================
archivos_encontrados = []
for patron in PATRONES_ARCHIVOS:
    archivos_encontrados.extend(RAW_DIR.rglob(patron))

# Evitar duplicados de ruta si un archivo encaja en más de un patrón
archivos_csv = sorted(set(archivos_encontrados), key=clave_cronologica)

if not archivos_csv:
    raise FileNotFoundError(
        f"No se encontraron archivos CSV en '{RAW_DIR}'. "
        "Comprueba que los CSV descomprimidos estén ahí."
    )

print(f"Se han encontrado {len(archivos_csv)} archivos CSV para procesar:")
for r in archivos_csv[:6]:
    print(f"  - {r.name}")
if len(archivos_csv) > 6:
    print(f"  ... ({len(archivos_csv) - 6} archivos más)")

partes_horarias = []
for idx, ruta in enumerate(archivos_csv, start=1):
    print(f"[{idx}/{len(archivos_csv)}] Procesando {ruta.name}...")
    df_parcial = cargar_y_agregar_csv(ruta)
    partes_horarias.append(df_parcial)

df_bicing = pd.concat(partes_horarias, ignore_index=True)
del partes_horarias
gc.collect()

df_bicing = (
    df_bicing.sort_values(["station_id", "timestamp"])
    .drop_duplicates(subset=["station_id", "timestamp"], keep="last")
    .reset_index(drop=True)
)

# ==============================================================================
# 3. DESCARGAR METEOROLOGÍA HORARIA DE OPEN-METEO PARA BARCELONA
# ==============================================================================
fecha_inicio = df_bicing["timestamp"].min().strftime("%Y-%m-%d")
fecha_fin = df_bicing["timestamp"].max().strftime("%Y-%m-%d")

print(f"Descargando meteorología de Open-Meteo desde {fecha_inicio} hasta {fecha_fin}...")

url_meteo = "https://archive-api.open-meteo.com/v1/archive"
params_meteo = {
    "latitude": 41.3851,
    "longitude": 2.1734,
    "start_date": fecha_inicio,
    "end_date": fecha_fin,
    "hourly": "temperature_2m,precipitation,rain,wind_speed_10m,relative_humidity_2m",
    "timezone": "Europe/Madrid",
}

resp = requests.get(url_meteo, params=params_meteo, timeout=60)
resp.raise_for_status()
meteo_json = resp.json()

df_meteo = pd.DataFrame(meteo_json["hourly"])
df_meteo["timestamp"] = (
    pd.to_datetime(df_meteo["time"])
    .dt.tz_localize("Europe/Madrid", ambiguous="NaT", nonexistent="shift_forward")
    .dt.floor("h")
)
df_meteo = df_meteo.dropna(subset=["timestamp"]).drop(columns=["time"])

# ==============================================================================
# 4. CRUCE CON METEOROLOGÍA Y METADATOS DE ESTACIÓN (SI EXISTEN)
# ==============================================================================
df = pd.merge(df_bicing, df_meteo, on="timestamp", how="inner")
del df_bicing, df_meteo
gc.collect()

try:
    df_info = pd.read_csv(RUTA_INFO_CSV)
    info_id = "station_id" if "station_id" in df_info.columns else "id"
    cols_info = [info_id] + [
        c for c in ["lat", "lon", "altitude", "capacity"] if c in df_info.columns
    ]
    df = pd.merge(
        df,
        df_info[cols_info].rename(columns={info_id: "station_id"}),
        on="station_id",
        how="left",
    )
except FileNotFoundError:
    print(
        "Aviso: no se encontró el CSV de información de estaciones; se continúa "
        "sin lat/lon/altitud."
    )

# ==============================================================================
# 5. CREAR LAGS Y TARGET SIN DATA LEAKAGE (COMPROBANDO CONTINUIDAD HORARIA)
# ==============================================================================
df = df.sort_values(["station_id", "timestamp"]).reset_index(drop=True)

prev_ts = df.groupby("station_id")["timestamp"].shift(1)
next_ts = df.groupby("station_id")["timestamp"].shift(-1)

es_hora_anterior_exacta = (df["timestamp"] - prev_ts) == pd.Timedelta(hours=1)
es_hora_siguiente_exacta = (next_ts - df["timestamp"]) == pd.Timedelta(hours=1)

df["bicis_lag_1h"] = df.groupby("station_id")["bicis_disp"].shift(1)
df.loc[~es_hora_anterior_exacta, "bicis_lag_1h"] = np.nan

df["bicis_lag_2h"] = df.groupby("station_id")["bicis_disp"].shift(2)
prev_2h_ts = df.groupby("station_id")["timestamp"].shift(2)
df.loc[(df["timestamp"] - prev_2h_ts) != pd.Timedelta(hours=2), "bicis_lag_2h"] = np.nan

df["bicis_lag_24h"] = df.groupby("station_id")["bicis_disp"].shift(24)
prev_24h_ts = df.groupby("station_id")["timestamp"].shift(24)
df.loc[(df["timestamp"] - prev_24h_ts) != pd.Timedelta(hours=24), "bicis_lag_24h"] = np.nan

df["delta_bicis_1h"] = df["bicis_disp"] - df["bicis_lag_1h"]

df["hora"] = df["timestamp"].dt.hour
df["dia_semana"] = df["timestamp"].dt.dayofweek
df["es_fin_de_semana"] = (df["dia_semana"] >= 5).astype(int)

df["target_bicis_t_plus_1h"] = df.groupby("station_id")["bicis_disp"].shift(-1)
df.loc[~es_hora_siguiente_exacta, "target_bicis_t_plus_1h"] = np.nan

columnas_criticas = [
    "bicis_lag_1h",
    "bicis_lag_24h",
    "temperature_2m",
    "precipitation",
    "target_bicis_t_plus_1h",
]
df_final = df.dropna(subset=columnas_criticas).copy()
del df
gc.collect()

# ==============================================================================
# 6. GUARDAR DATASET FINAL EN EL REPO (RECUERDA AÑADIR data/ AL .gitignore)
# ==============================================================================
df_final.to_parquet(RUTA_SALIDA_PARQUET, index=False)

print(f"Dataset guardado en: {RUTA_SALIDA_PARQUET}")
print(f"Filas finales: {len(df_final):,} | Columnas: {df_final.shape[1]}")
print(
    f"Rango temporal: {df_final['timestamp'].min()} -> "
    f"{df_final['timestamp'].max()}"
)