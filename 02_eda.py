from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Rutas del proyecto
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "bicing_bcn_horaria_limpia.parquet"
FIG_DIR = BASE_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 2. Inspección general (leyendo solo metadata / esquema y muestra)
df = pd.read_parquet(DATA_PATH)

print("=== RESUMEN GENERAL DEL DATASET ===")
print(f"Filas: {len(df):,} | Columnas: {df.shape[1]}")
print(f"Rango temporal: {df['timestamp'].min()} -> {df['timestamp'].max()}")
print(f"Estaciones únicas: {df['station_id'].nunique()}")
print("\nColumnas y tipos de datos:")
print(df.dtypes)

print("\nValores nulos por columna:")
nulos = df.isna().sum()
print(nulos[nulos > 0] if nulos.sum() > 0 else "¡0 nulos en todo el dataset!")

print("\nEstadísticos descriptivos (columnas numéricas clave):")
cols_desc = [c for c in df.columns if c not in ("station_id", "timestamp")]
print(df[cols_desc].describe().T[["count", "mean", "std", "min", "50%", "max"]])

# Detectar columna objetivo (+1h) si existe con otro nombre parecido
posibles_target = [c for c in df.columns if "target" in c.lower() or "t_plus_1" in c.lower()]
target_col = posibles_target[0] if posibles_target else "num_bikes_available"

# 3. Gráfico 1: Evolución mensual media de bicis disponibles
df["anio_mes"] = df["timestamp"].dt.tz_convert("UTC").dt.to_period("M").astype(str)
mensual = df.groupby("anio_mes", as_index=False)["bicis_disp"].mean()

plt.figure(figsize=(12, 4.5))
plt.plot(mensual["anio_mes"], mensual["bicis_disp"], marker="o", markersize=3, linewidth=1.5)
plt.title("Media mensual de bicicletas disponibles por estación (Bicing BCN)")
plt.xlabel("Mes")
plt.ylabel("Bicicletas disponibles (media)")
plt.xticks(mensual["anio_mes"][::6], rotation=45, ha="right")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "01_evolucion_mensual.png", dpi=150)
plt.close()

# 4. Gráfico 2: Patrón horario (laborables vs fin de semana)
df["hora"] = df["timestamp"].dt.hour
es_finde = df["es_fin_de_semana"] == 1 if "es_fin_de_semana" in df.columns else df["dia_semana"].isin([5, 6])
df["tipo_dia"] = np.where(es_finde, "Fin de semana", "Laborable")

perfil_horario = (
    df.groupby(["tipo_dia", "hora"], as_index=False)["bicis_disp"]
    .mean()
)

plt.figure(figsize=(10, 4.5))
for tipo, grp in perfil_horario.groupby("tipo_dia"):
    plt.plot(grp["hora"], grp["bicis_disp"], marker="o", markersize=4, linewidth=2, label=tipo)
plt.title("Patrón horario medio: días laborables vs. fin de semana")
plt.xlabel("Hora del día")
plt.ylabel("Bicicletas disponibles (media)")
plt.xticks(range(0, 24))
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "02_patron_horario.png", dpi=150)
plt.close()

# 5. Gráfico 3: Top 10 estaciones con mayor variabilidad
top_est = (
    df.groupby("station_id", as_index=False)
    .agg(
        media_bicis=("bicis_disp", "mean"),
        std_bicis=("bicis_disp", "std"),
        n_horas=("timestamp", "count"),
    )
    .sort_values("std_bicis", ascending=False)
    .head(10)
)
print("\nTop 10 estaciones por desviación estándar de bicis disponibles:")
print(top_est.to_string(index=False))

plt.figure(figsize=(9, 4.5))
plt.barh(top_est["station_id"].astype(str)[::-1], top_est["std_bicis"][::-1])
plt.title("Top 10 estaciones con mayor variabilidad horaria (std)")
plt.xlabel("Desviación estándar de bicicletas disponibles")
plt.ylabel("ID de estación")
plt.tight_layout()
plt.savefig(FIG_DIR / "03_top10_variabilidad_estaciones.png", dpi=150)
plt.close()

print(f"\nGráficos guardados en: {FIG_DIR}")