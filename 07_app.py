import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Disponibilidad Bicing BCN", page_icon="🚲", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "modelo_bicing.joblib"
DEMO_PATH = BASE_DIR / "data" / "processed" / "app_demo_data.parquet"

LAT_BCN = 41.3874
LON_BCN = 2.1686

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

METEO_COLS = [
    "temperature_2m",
    "precipitation",
    "rain",
    "wind_speed_10m",
    "relative_humidity_2m",
]


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def texto_bicis(n: int) -> str:
    return f"{n} bici" if n == 1 else f"{n} bicis"


def icono_y_estado_tiempo(
    temp_c: float,
    rain_mm: float,
    precip_mm: float,
    humidity_pct: float,
    weather_code: float | None = None,
    lluvia_simulada: bool = False,
) -> tuple[str, str]:
    code = int(weather_code) if weather_code is not None and pd.notna(weather_code) else None

    if code in (95, 96, 99) or (lluvia_simulada and rain_mm >= 15.0):
        return "⛈️", "Tormenta con relámpagos"
    if rain_mm >= 2.5 or precip_mm >= 2.5 or code in (63, 65, 67, 81, 82):
        return "🌧️", "Lluvia"
    if rain_mm >= 0.2 or precip_mm >= 0.2 or code in (51, 53, 55, 56, 57, 61, 66, 80):
        return "🌦️", "Lluvia débil"
    if code in (3, 45, 48) or humidity_pct >= 85.0:
        return "☁️", "Nublado"
    if code in (1, 2) or humidity_pct >= 70.0:
        return "⛅", "Intervalos nubosos"
    return "☀️", "Soleado / despejado"


@st.cache_resource
def cargar_modelo():
    return joblib.load(MODEL_PATH)


@st.cache_data
def cargar_datos():
    df = pd.read_parquet(DEMO_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def obtener_meteo_semana(fecha_obj: datetime.date) -> dict[int, dict[str, float]] | None:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": LAT_BCN,
        "longitude": LON_BCN,
        "hourly": ",".join(METEO_COLS + ["weather_code"]),
        "start_date": fecha_obj.isoformat(),
        "end_date": fecha_obj.isoformat(),
        "timezone": "Europe/Madrid",
    }
    try:
        resp = requests.get(url, params=params, timeout=5)
        resp.raise_for_status()
        hourly = resp.json().get("hourly", {})
        if not hourly.get("time"):
            return None
        df_w = pd.DataFrame(hourly)
        df_w["hora"] = pd.to_datetime(df_w["time"]).dt.hour
        cols_disp = [c for c in METEO_COLS + ["weather_code"] if c in df_w.columns]
        return df_w.groupby("hora", as_index=True)[cols_disp].mean().to_dict("index")
    except Exception:
        return None


def aplicar_meteo(
    df_features: pd.DataFrame,
    meteo_por_hora: dict[int, dict[str, float]] | None,
    hora_idx: int,
) -> pd.DataFrame:
    out = df_features.copy()
    if meteo_por_hora and hora_idx in meteo_por_hora:
        for col in METEO_COLS:
            val = meteo_por_hora[hora_idx].get(col)
            if col in out.columns and val is not None and pd.notna(val):
                out[col] = float(val)
    return out


st.title("🚲 Disponibilidad estimada de Bicing")
st.caption("Consulta de bicicletas disponibles, porcentaje de ocupación y estaciones cercanas a la hora elegida.")

if not MODEL_PATH.exists() or not DEMO_PATH.exists():
    st.error("Primero ejecuta `05_preparacion_app.py` para generar el modelo y los datos de la demo.")
    st.stop()

modelo = cargar_modelo()
df_demo = cargar_datos()

# Barra lateral de controles
st.sidebar.header("Configuración de consulta")

estaciones_df = (
    df_demo[["station_id", "nombre_estacion", "capacidad", "lat", "lon"]]
    .drop_duplicates(subset=["station_id"])
    .sort_values("station_id")
)
opciones_est = {
    f"{int(r.station_id)} — {r.nombre_estacion}": int(r.station_id)
    for r in estaciones_df.itertuples()
}
etiqueta_sel = st.sidebar.selectbox("Selecciona estación", list(opciones_est.keys()))
station_id = opciones_est[etiqueta_sel]

df_est = df_demo[df_demo["station_id"] == station_id].sort_values("timestamp").reset_index(drop=True)
tz = df_est["timestamp"].dt.tz
max_fecha_hist = df_est["timestamp"].max().date()

fecha_actual = datetime.date.today()
limite_meteo = fecha_actual + datetime.timedelta(days=7)
fecha_manana = fecha_actual + datetime.timedelta(days=1)

fecha_sel = st.sidebar.date_input("Fecha", value=fecha_manana)

col_h, col_m = st.sidebar.columns(2)
with col_h:
    hora_sel = st.selectbox("Hora (0–23)", list(range(0, 24)), index=10)
with col_m:
    minuto_sel = st.selectbox("Minuto (00–59)", [f"{m:02d}" for m in range(0, 60)], index=20)

minuto_int = int(minuto_sel)
ts_objetivo = pd.Timestamp(
    year=fecha_sel.year,
    month=fecha_sel.month,
    day=fecha_sel.day,
    hour=hora_sel,
    minute=minuto_int,
    tz=tz,
)

hora_previa = (int(hora_sel) - 1) % 24
ts_previa = ts_objetivo - pd.Timedelta(hours=1)
dia_semana_prev = int(ts_previa.dayofweek)
es_fecha_futura = fecha_sel > max_fecha_hist

if not es_fecha_futura:
    diffs = (df_est["timestamp"] - ts_previa).abs()
    idx_cercano = int(diffs.idxmin())
    fila_base = df_est.loc[[idx_cercano]].copy()
    ts_base_real = fila_base["timestamp"].iloc[0]
else:
    sub_patron = df_est[(df_est["dia_semana"] == dia_semana_prev) & (df_est["hora"] == hora_previa)]
    if sub_patron.empty:
        sub_patron = df_est[df_est["hora"] == hora_previa]
    if sub_patron.empty:
        sub_patron = df_est

    fila_base = sub_patron.iloc[[0]].copy()
    for col in FEATURE_COLS:
        fila_base[col] = float(sub_patron[col].mean())
    ts_base_real = None

st.sidebar.divider()
st.sidebar.subheader("Simulación opcional (pruebas)")
forzar_pocas = st.sidebar.checkbox("Simular escasez en esta estación (bicis previas = 0)", value=False)
simular_lluvia = st.sidebar.checkbox("Simular lluvia intensa (+15 mm/h)", value=False)
umbral_bajo = st.sidebar.slider("Umbral de pocas bicis para recomendar", min_value=1, max_value=5, value=2)

# Regla de ventana de 7 días para consultar meteorología externa
usar_meteo_api = fecha_sel <= limite_meteo
meteo_hora = obtener_meteo_semana(fecha_sel) if usar_meteo_api else None

X_input = fila_base[FEATURE_COLS].copy()
X_input["hora"] = hora_previa
X_input["dia_semana"] = dia_semana_prev
X_input["es_fin_de_semana"] = int(dia_semana_prev >= 5)
X_input = aplicar_meteo(X_input, meteo_hora, hora_previa)

if forzar_pocas:
    X_input["bicis_disp"] = 0.0
    X_input["bicis_mecanicas"] = 0.0
    X_input["bicis_electricas"] = 0.0
    X_input["bicis_lag_1h"] = 0.0
    X_input["bicis_lag_2h"] = 1.0
    X_input["bicis_lag_24h"] = 1.0
    X_input["delta_bicis_1h"] = 0.0
    X_input["anclajes_libres"] = float(fila_base["capacidad"].iloc[0])

if simular_lluvia:
    X_input["precipitation"] = X_input["precipitation"] + 15.0
    X_input["rain"] = X_input["rain"] + 15.0
    X_input["relative_humidity_2m"] = np.clip(X_input["relative_humidity_2m"] + 20.0, 0.0, 100.0)

pred_raw = float(np.clip(modelo.predict(X_input)[0], 0.0, None))
bicis_est = int(round(pred_raw))
capacidad_est = int(round(float(fila_base["capacidad"].iloc[0])))
pct_ocupacion = int(round(np.clip((bicis_est / max(capacidad_est, 1)) * 100.0, 0.0, 100.0)))
hora_formateada = f"{hora_sel:02d}:{minuto_sel}"

temp_esperada = float(X_input["temperature_2m"].iloc[0])
rain_esperada = float(X_input["rain"].iloc[0])
precip_esperada = float(X_input["precipitation"].iloc[0])
hum_esperada = float(X_input["relative_humidity_2m"].iloc[0])
w_code = meteo_hora.get(hora_previa, {}).get("weather_code") if (usar_meteo_api and meteo_hora and not simular_lluvia) else None
icono_t, desc_t = icono_y_estado_tiempo(
    temp_c=temp_esperada,
    rain_mm=rain_esperada,
    precip_mm=precip_esperada,
    humidity_pct=hum_esperada,
    weather_code=w_code,
    lluvia_simulada=simular_lluvia,
)

if usar_meteo_api and meteo_hora and hora_previa in meteo_hora:
    st.caption(
        f"Fecha dentro de la ventana de 7 días (hasta {limite_meteo.strftime('%d/%m/%Y')}): "
        f"meteorología consultada en API para esa franja."
    )
elif es_fecha_futura:
    st.caption(
        f"Fecha posterior a {limite_meteo.strftime('%d/%m/%Y')} (+7 días): sin consulta a API meteorológica; "
        f"estimado con el patrón histórico de esta estación para ese día de la semana."
    )
elif ts_base_real != ts_previa:
    st.caption(
        f"Usando el registro más cercano disponible en el dataset: `{ts_base_real.strftime('%Y-%m-%d %H:%M')}`."
    )

col1, col2, col3, col4 = st.columns(4)
col1.metric(f"Bicis estimadas ({hora_formateada})", texto_bicis(bicis_est))
col2.metric(f"Ocupación estimada ({hora_formateada})", f"{pct_ocupacion}%")
col3.metric("Capacidad estación", f"{capacidad_est} anclajes")
col4.metric(f"Tiempo esperado ({hora_formateada})", f"{icono_t} {temp_esperada:.1f} °C", delta=desc_t)

if simular_lluvia or forzar_pocas:
    st.caption(
        f"Simulación activa — estimación continua sin redondear: **{pred_raw:.2f} bicis** "
        f"(lluvia en entrada: `{rain_esperada:.1f} mm/h`, humedad: `{hum_esperada:.0f}%`)."
    )

st.info(
    f"En la estación **{etiqueta_sel}** el **{fecha_sel.strftime('%d/%m/%Y')}** a las **{hora_formateada}** "
    f"(tiempo previsto: **{icono_t} {desc_t}**, **{temp_esperada:.1f} °C**) "
    f"se estiman **{texto_bicis(bicis_est)} disponibles** "
    f"(aprox. **{pct_ocupacion}%** de su capacidad)."
)

# Recomendación de estaciones cercanas si hay pocas bicis
if bicis_est <= umbral_bajo:
    st.warning(
        f"⚠️ Disponibilidad baja prevista a las {hora_formateada} (≤ {texto_bicis(umbral_bajo)}). "
        f"Estaciones más cercanas con mayor disponibilidad a las {hora_formateada}:"
    )

    if not es_fecha_futura:
        misma_hora = df_demo[df_demo["timestamp"] == ts_base_real].copy()
    else:
        sub_red = df_demo[(df_demo["dia_semana"] == dia_semana_prev) & (df_demo["hora"] == hora_previa)]
        if sub_red.empty:
            sub_red = df_demo[df_demo["hora"] == hora_previa]
        meta_cols = ["station_id", "nombre_estacion", "capacidad", "lat", "lon"]
        meta_est = sub_red[meta_cols].drop_duplicates("station_id")
        medias_est = sub_red.groupby("station_id", as_index=False)[FEATURE_COLS].mean()
        misma_hora = meta_est.merge(medias_est, on="station_id", how="inner")
        misma_hora["hora"] = hora_previa
        misma_hora["dia_semana"] = dia_semana_prev
        misma_hora["es_fin_de_semana"] = int(dia_semana_prev >= 5)

    misma_hora = misma_hora[misma_hora["station_id"] != station_id].copy()
    if usar_meteo_api:
        misma_hora = aplicar_meteo(misma_hora, meteo_hora, hora_previa)
    if simular_lluvia:
        misma_hora["precipitation"] = misma_hora["precipitation"] + 15.0
        misma_hora["rain"] = misma_hora["rain"] + 15.0
        misma_hora["relative_humidity_2m"] = np.clip(misma_hora["relative_humidity_2m"] + 20.0, 0.0, 100.0)

    if not misma_hora.empty:
        pred_vec = np.clip(modelo.predict(misma_hora[FEATURE_COLS]), 0.0, None)
        misma_hora["bicis_enteras"] = np.rint(pred_vec).astype(int)
        cap_vec = np.maximum(np.rint(misma_hora["capacidad"].to_numpy(dtype=float)).astype(int), 1)
        misma_hora["pct_entero"] = np.clip(
            np.rint((misma_hora["bicis_enteras"].to_numpy(dtype=float) / cap_vec) * 100.0).astype(int),
            0,
            100,
        )

        lat_o = fila_base["lat"].iloc[0]
        lon_o = fila_base["lon"].iloc[0]
        if pd.notna(lat_o) and pd.notna(lon_o) and misma_hora["lat"].notna().any():
            misma_hora["distancia_km"] = haversine_km(
                lat_o, lon_o, misma_hora["lat"].to_numpy(), misma_hora["lon"].to_numpy()
            )
            candidatas = (
                misma_hora[misma_hora["bicis_enteras"] > umbral_bajo]
                .sort_values(["distancia_km", "bicis_enteras"], ascending=[True, False])
                .head(5)
            )
            cols_mostrar = ["station_id", "nombre_estacion", "distancia_km", "bicis_enteras", "pct_entero"]
            col_bicis_label = f"Bicis estimadas ({hora_formateada})"
            tabla = candidatas[cols_mostrar].rename(columns={
                "station_id": "ID",
                "nombre_estacion": "Estación",
                "distancia_km": "Distancia (km)",
                "bicis_enteras": col_bicis_label,
                "pct_entero": "Ocupación (%)",
            })
            st.dataframe(
                tabla.style.format({
                    "Distancia (km)": "{:.2f}",
                    col_bicis_label: "{:d}",
                    "Ocupación (%)": "{:d}%",
                }),
                use_container_width=True,
                hide_index=True,
            )

            mapa_df = pd.concat([
                pd.DataFrame({"lat": [lat_o], "lon": [lon_o]}),
                candidatas[["lat", "lon"]].dropna(),
            ], ignore_index=True)
            st.map(mapa_df)
        else:
            candidatas = misma_hora.sort_values("bicis_enteras", ascending=False).head(5)
            col_bicis_label = f"Bicis estimadas ({hora_formateada})"
            st.dataframe(
                candidatas[["station_id", "nombre_estacion", "bicis_enteras", "pct_entero"]].rename(columns={
                    "station_id": "ID",
                    "nombre_estacion": "Estación",
                    "bicis_enteras": col_bicis_label,
                    "pct_entero": "Ocupación (%)",
                }),
                use_container_width=True,
                hide_index=True,
            )
else:
    st.success(f"Disponibilidad suficiente prevista a las {hora_formateada} (> {texto_bicis(umbral_bajo)}).")