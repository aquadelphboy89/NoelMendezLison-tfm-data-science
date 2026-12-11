from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor

# 1. Rutas
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "bicing_bcn_horaria_limpia.parquet"
OUT_DIR = BASE_DIR / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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

print("Cargando dataset...")
t0 = time.time()
cols_a_leer = list(dict.fromkeys(["timestamp", TARGET_COL] + FEATURE_COLS))
df = pd.read_parquet(DATA_PATH, columns=cols_a_leer)

# Asegurar orden cronológico y eliminar filas sin objetivo o sin variables de entrada
df = df.sort_values("timestamp").dropna(subset=[TARGET_COL] + FEATURE_COLS).reset_index(drop=True)
print(f"Dataset cargado y limpio en {time.time() - t0:.1f}s | Filas útiles: {len(df):,}")

# 2. División temporal (sin mezclar pasado y futuro)
tz = df["timestamp"].dt.tz
corte_2025 = pd.Timestamp("2025-01-01 00:00:00", tz=tz)
corte_2026 = pd.Timestamp("2026-01-01 00:00:00", tz=tz)

train_df = df[df["timestamp"] < corte_2025]
val_df = df[(df["timestamp"] >= corte_2025) & (df["timestamp"] < corte_2026)]
test_df = df[df["timestamp"] >= corte_2026]

X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL].to_numpy(dtype=np.float64)
X_val, y_val = val_df[FEATURE_COLS], val_df[TARGET_COL].to_numpy(dtype=np.float64)
X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL].to_numpy(dtype=np.float64)

print(f"Split -> Train: {len(train_df):,} | Validación (2025): {len(val_df):,} | Test (2026): {len(test_df):,}")


def evaluar(y_true, y_pred):
    y_pred_clip = np.clip(y_pred, 0.0, None)
    mae = mean_absolute_error(y_true, y_pred_clip)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred_clip))
    r2 = r2_score(y_true, y_pred_clip)
    return mae, rmse, r2


resultados = []

# 3. Baseline de persistencia (bicis_disp actual como predicción de t+1h)
pred_val_pers = val_df["bicis_disp"].to_numpy(dtype=np.float64)
pred_test_pers = test_df["bicis_disp"].to_numpy(dtype=np.float64)

val_mae, val_rmse, val_r2 = evaluar(y_val, pred_val_pers)
test_mae, test_rmse, test_r2 = evaluar(y_test, pred_test_pers)
resultados.append({
    "modelo": "Persistencia (Baseline)",
    "tiempo_s": 0.0,
    "val_MAE": val_mae,
    "val_RMSE": val_rmse,
    "val_R2": val_r2,
    "test_MAE": test_mae,
    "test_RMSE": test_rmse,
    "test_R2": test_r2,
})

# 4. Modelos de scikit-learn a comparar
modelos = [
    ("LinearRegression", LinearRegression(n_jobs=-1)),
    ("DecisionTree (max_depth=12)", DecisionTreeRegressor(max_depth=12, random_state=42)),
    (
        "RandomForest (n=40, depth=12)",
        RandomForestRegressor(
            n_estimators=40,
            max_depth=12,
            max_samples=0.35,  # acelera mucho el entrenamiento manteniendo variedad
            n_jobs=-1,
            random_state=42,
        ),
    ),
]

for nombre, modelo in modelos:
    print(f"\nEntrenando {nombre}...")
    inicio = time.time()
    modelo.fit(X_train, y_train)
    duracion = time.time() - inicio

    val_mae, val_rmse, val_r2 = evaluar(y_val, modelo.predict(X_val))
    test_mae, test_rmse, test_r2 = evaluar(y_test, modelo.predict(X_test))

    resultados.append({
        "modelo": nombre,
        "tiempo_s": round(duracion, 1),
        "val_MAE": val_mae,
        "val_RMSE": val_rmse,
        "val_R2": val_r2,
        "test_MAE": test_mae,
        "test_RMSE": test_rmse,
        "test_R2": test_r2,
    })
    print(f"Terminado en {duracion:.1f}s | Val MAE: {val_mae:.4f} | Test MAE: {test_mae:.4f}")

# 5. Tabla comparativa final
res_df = pd.DataFrame(resultados).sort_values("val_MAE")
print("\n=== COMPARATIVA DE MODELOS (ORDENADO POR MENOR MAE EN VALIDACIÓN 2025) ===")
print(res_df.to_string(index=False))

res_path = OUT_DIR / "metricas_modelos.csv"
res_df.to_csv(res_path, index=False)
print(f"\nTabla guardada en: {res_path}")