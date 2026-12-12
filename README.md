# 🚲 Predicción de disponibilidad de Bicing (Barcelona)

Aplicación web interactiva desarrollada con **Streamlit** y **scikit-learn** (`RandomForestRegressor`) para estimar la disponibilidad de bicicletas en estaciones de Bicing de Barcelona a una fecha y hora concretas, con integración meteorológica (Open-Meteo), simulación de escenarios (*what-if*) y recomendación de estaciones cercanas cuando la disponibilidad es baja.

## 📁 Estructura del repositorio

* `01_descarga_datos.py`: lectura de los CSV mensuales colocados en `data/raw/`, descarga del histórico meteorológico en Open-Meteo, limpieza y generación de variables con retardos (*lags*).
* `02_eda.py`: análisis exploratorio de datos (EDA).
* `03_modelo.py`: entrenamiento y evaluación comparativa de modelos predictivos (`Persistencia`, `LinearRegression`, `DecisionTreeRegressor` y `RandomForestRegressor`).
* `04_comparativas_graficas.py`: generación de gráficas comparativas de métricas (`MAE` y `RMSE`).
* `05_preparacion_app.py`: entrenamiento del modelo final (`modelo_bicing.joblib`) y generación del dataset ligero para la aplicación (`app_demo_data.parquet`).
* `06_actualizar_coordenadas.py`: actualización y verificación de coordenadas y nombres reales de las estaciones.
* `07_app.py`: aplicación web interactiva en Streamlit.
* `models/modelo_bicing.joblib`: modelo `RandomForestRegressor` entrenado y serializado.
* `data/processed/app_demo_data.parquet`: dataset ligero preparado para la ejecución inmediata de la app.
* `reports/figures/`: gráficos generados durante el análisis y la evaluación (`01_evolucion_mensual.png`, `02_patron_horario.png`, `03_top10_variabilidad_estaciones.png`, `04_comparativa_modelos.png`).
* `reports/metricas_modelos.csv`: tabla resumen con las métricas obtenidas por los modelos.
* `requirements.txt`: dependencias de Python necesarias para ejecutar el proyecto.
* `.gitignore`: exclusión de entornos virtuales, archivos temporales, datos brutos y ficheros pesados.

## ⚙️ Requisitos previos

* **Python 3.10+** (recomendado 3.10 o 3.11).
* Conexión a internet para consultar la API de **Open-Meteo** en fechas dentro de la ventana de 7 días desde la consulta (si no hay conexión o la fecha es posterior a `+7 días`, la aplicación continúa funcionando utilizando los patrones históricos sin llamar a la API).

## 🚀 Instalación y ejecución rápida

1. **Clonar el repositorio**
   ```bash
   git clone <URL_DEL_REPOSITORIO>
   cd <NOMBRE_DE_LA_CARPETA>
   ```

2. **Crear y activar un entorno virtual**
   * **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   * **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instalar dependencias**
   ```bash
   pip install -r requirements.txt
   ```

4. **Ejecutar la aplicación web**
   ```bash
   streamlit run 07_app.py
   ```
   La aplicación se abrirá en tu navegador local (habitualmente en `http://localhost:8501`).

## 🔄 Reproducir el pipeline completo (opcional)

Por su tamaño (`data/raw/` con los CSV históricos sin procesar y `data/processed/bicing_bcn_horaria_limpia.parquet` con ~483 MB), los datos brutos y el dataset horario completo no se incluyen en el repositorio. Como `app_demo_data.parquet` y `modelo_bicing.joblib` ya vienen incluidos, no hace falta reentrenar para probar la aplicación web.

### Fuente de los datos iniciales y preparación

* **Catálogo original:** los ficheros históricos mensuales de estado de las estaciones de Bicing provienen del portal oficial de datos abiertos:  
  [Estado de las estaciones del nuevo Bicing de la ciudad de Barcelona (`datos.gob.es`)](https://datos.gob.es/es/catalogo/l01080193-estado-de-las-estaciones-del-nuevo-bicing-de-la-ciudad-de-barcelona1)
* **Cobertura temporal utilizada:** desde **marzo de 2019 hasta abril de 2026**, a razón de **un fichero CSV por mes**, con la excepción de **noviembre de 2025** y **enero de 2026** (meses no disponibles en el catálogo en el momento de la descarga).
* **Cómo cargar los CSV:** descarga desde el enlace anterior los ficheros CSV mensuales que desees procesar (desde un único mes hasta la serie completa) y colócalos dentro de la carpeta `data/raw/` antes de ejecutar el primer script. *(Nota: al tratarse de una fuente externa abierta, futuros cambios en las URLs o en los nombres de columnas del catálogo podrían requerir adaptar el mapeo de columnas en `01_descarga_datos.py`.)*

### Orden de ejecución del pipeline

1. `python 01_descarga_datos.py` — Lectura de los CSV en `data/raw/`, descarga de meteorología en Open-Meteo y generación de `bicing_bcn_horaria_limpia.parquet`.
2. `python 02_eda.py` — Análisis exploratorio de datos.
3. `python 03_modelo.py` — Entrenamiento y evaluación de modelos.
4. `python 04_comparativas_graficas.py` — Generación de gráficas comparativas y métricas.
5. `python 05_preparacion_app.py` — Entrenamiento del modelo final y generación de los datos ligeros para la aplicación.
6. `python 06_actualizar_coordenadas.py` — Actualización de coordenadas y nombres de estaciones.
7. `streamlit run 07_app.py` — Lanzamiento de la aplicación web.

## 🧪 Funcionalidades de la aplicación

* **Consulta por estación, fecha y hora (`HH:MM`):** muestra las bicicletas estimadas, el porcentaje de ocupación y la capacidad total de la estación elegida.
* **Meteorología y ventana de 7 días:** cuando la fecha seleccionada es menor o igual a `fecha_actual + 7 días`, consulta variables meteorológicas en Open-Meteo y muestra la temperatura esperada junto con un icono y descripción del estado del tiempo; para fechas posteriores, evita la consulta externa y usa patrones históricos.
* **Simulación de escenarios (*what-if*):** permite simular escasez en la estación, simular lluvia intensa y ajustar el umbral de bicicletas para activar recomendaciones.
* **Recomendación de estaciones alternativas:** si la disponibilidad estimada cae por debajo del umbral configurado, calcula las distancias mediante la fórmula de Haversine, lista las estaciones cercanas con mejor disponibilidad y las muestra en un mapa interactivo.

## 📝 Notas

* Las cantidades de bicicletas y porcentajes de ocupación se muestran redondeados a números enteros para facilitar su lectura.
* Proyecto desarrollado como Trabajo de Fin de Máster (TFM) con fines académicos y de demostración.