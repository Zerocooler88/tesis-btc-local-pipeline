from __future__ import annotations

from pathlib import Path
from datetime import datetime

import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# =========================================================
# CONFIGURACION GENERAL
# =========================================================
PROYECTO_ROOT = Path(__file__).resolve().parent.parent

RUTA_BRONZE = (
    PROYECTO_ROOT
    / "data"
    / "bronze"
    / "spot"
    / "BTCUSDT"
    / "1m"
    / "btcusdt_spot_1m_bronze_2019_2026.parquet"
)

CARPETA_REPORTES = PROYECTO_ROOT / "reports" / "analisis_bronze_crudo_1m"
CARPETA_TABLAS = CARPETA_REPORTES / "tablas"
CARPETA_FIGURAS = CARPETA_REPORTES / "figuras"

CARPETA_REPORTES.mkdir(parents=True, exist_ok=True)
CARPETA_TABLAS.mkdir(parents=True, exist_ok=True)
CARPETA_FIGURAS.mkdir(parents=True, exist_ok=True)

RUTA_RESUMEN = CARPETA_REPORTES / "resumen_analisis.txt"

UMBRAL_MICROSEGUNDOS = 100_000_000_000_000

COLUMNAS_BASE_CORRELACION = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "number_of_trades",
    "quote_asset_volume",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "rango_hl_pct",
    "cuerpo_pct",
    "abs_log_return_1m",
    "volatilidad_rolling_60m",
]

COLUMNAS_HISTOGRAMA = [
    "close",
    "volume",
    "log_return_1m",
    "number_of_trades",
    "rango_hl_pct",
    "abs_log_return_1m",
]

COLUMNAS_BOXPLOT = [
    "log_return_1m",
    "rango_hl_pct",
    "volume",
    "number_of_trades",
    "abs_log_return_1m",
]

COLUMNAS_SERIES_MUESTREADAS = [
    "close",
    "volume",
    "number_of_trades",
    "log_return_1m",
    "abs_log_return_1m",
    "volatilidad_rolling_60m",
    "rango_hl_pct",
]


# =========================================================
# FUNCIONES BASICAS
# =========================================================
def validar_archivo_existe(ruta: Path, nombre_logico: str) -> None:
    if not ruta.exists():
        raise FileNotFoundError(f"No existe el archivo {nombre_logico}: {ruta}")


def guardar_figura(nombre_archivo: str) -> None:
    plt.tight_layout()
    plt.savefig(CARPETA_FIGURAS / nombre_archivo, dpi=220, bbox_inches="tight")
    plt.close()


def obtener_valores_muestreados(
    df: pl.DataFrame, columna: str, salto: int = 10
) -> np.ndarray:
    muestra = (
        df.with_row_index("idx")
        .filter(pl.col(columna).is_not_null() & ((pl.col("idx") % salto) == 0))
        .select(columna)
    )
    return muestra[columna].to_numpy()


def preparar_dataframe_bronze(df: pl.DataFrame) -> pl.DataFrame:
    columnas_float = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_asset_volume",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
    ]
    columnas_int = [
        "open_time",
        "close_time",
        "number_of_trades",
    ]

    exprs = []

    for col in columnas_float:
        if col in df.columns:
            exprs.append(pl.col(col).cast(pl.Float64, strict=False))

    for col in columnas_int:
        if col in df.columns:
            exprs.append(pl.col(col).cast(pl.Int64, strict=False))

    if exprs:
        df = df.with_columns(exprs)

    if "open_datetime_utc" not in df.columns and "open_time" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("open_time") >= UMBRAL_MICROSEGUNDOS)
            .then(pl.from_epoch(pl.col("open_time"), time_unit="us"))
            .otherwise(pl.from_epoch(pl.col("open_time"), time_unit="ms"))
            .alias("open_datetime_utc")
        )

    if "close_datetime_utc" not in df.columns and "close_time" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("close_time") >= UMBRAL_MICROSEGUNDOS)
            .then(pl.from_epoch(pl.col("close_time"), time_unit="us"))
            .otherwise(pl.from_epoch(pl.col("close_time"), time_unit="ms"))
            .alias("close_datetime_utc")
        )

    if "open_datetime_utc" not in df.columns:
        raise ValueError(
            "Bronze: no existe open_datetime_utc ni open_time para construirla"
        )

    df = df.sort("open_datetime_utc")

    df = df.with_columns(
        [
            pl.col("close").diff().alias("close_diff_1m"),
            ((pl.col("close") / pl.col("close").shift(1)) - 1).alias("return_1m"),
            (pl.col("close") / pl.col("close").shift(1)).log().alias("log_return_1m"),
            pl.col("close").log().diff().alias("log_diff_close_1m"),
            (pl.col("high") - pl.col("low")).alias("rango_hl_abs"),
            ((pl.col("high") - pl.col("low")) / pl.col("close")).alias("rango_hl_pct"),
            (pl.col("close") - pl.col("open")).abs().alias("cuerpo_abs"),
            ((pl.col("close") - pl.col("open")).abs() / pl.col("open")).alias(
                "cuerpo_pct"
            ),
        ]
    )

    df = df.with_columns(
        [
            pl.col("log_return_1m").abs().alias("abs_log_return_1m"),
            pl.col("log_return_1m")
            .rolling_std(window_size=60)
            .alias("volatilidad_rolling_60m"),
            pl.col("open_datetime_utc").dt.strftime("%Y-%m").alias("periodo_mes"),
            pl.col("open_datetime_utc").dt.year().alias("año"),
            pl.col("open_datetime_utc").dt.month().alias("mes"),
            pl.col("open_datetime_utc").dt.date().alias("fecha"),
        ]
    )

    return df


def cargar_bronze() -> pl.DataFrame:
    validar_archivo_existe(RUTA_BRONZE, "Bronze")

    print("=" * 70)
    print("INICIO DEL ANALISIS EXPLORATORIO DE LA CAPA BRONZE 1 MINUTO")
    print("ANALISIS DEL DATASET ORIGINAL CRUDO ANTES DEL PROCESAMIENTO")
    print(f"Leyendo Bronze desde: {RUTA_BRONZE}")

    bronze = pl.read_parquet(RUTA_BRONZE)
    bronze = preparar_dataframe_bronze(bronze)

    print(f"Filas Bronze: {bronze.height:,}")
    print(f"Columnas Bronze: {bronze.width}")
    print("=" * 70)

    return bronze


# =========================================================
# RESUMEN DE ESTADO DEL DATASET
# =========================================================
def calcular_huecos(df: pl.DataFrame) -> tuple[int, int | None]:
    aux = df.select(
        [
            pl.col("open_datetime_utc"),
            pl.col("open_datetime_utc").diff().alias("delta_tiempo"),
        ]
    )

    huecos = aux.filter(
        pl.col("delta_tiempo").is_not_null()
        & (pl.col("delta_tiempo") != pl.duration(minutes=1))
    )

    cantidad_huecos = huecos.height

    if cantidad_huecos > 0:
        max_segundos = int(
            huecos.select(pl.col("delta_tiempo").dt.total_seconds().max()).item()
        )
    else:
        max_segundos = None

    return cantidad_huecos, max_segundos


def construir_tabla_resumen_estado(bronze: pl.DataFrame) -> pl.DataFrame:
    duplicados = bronze.select(
        (pl.len() - pl.col("open_datetime_utc").n_unique()).alias("duplicados")
    ).item()

    huecos, max_hueco = calcular_huecos(bronze)

    tabla = pl.DataFrame(
        [
            {
                "dataset": "bronze_crudo_1m",
                "filas": bronze.height,
                "columnas": bronze.width,
                "fecha_minima": str(bronze["open_datetime_utc"].min()),
                "fecha_maxima": str(bronze["open_datetime_utc"].max()),
                "duplicados_por_minuto": int(duplicados),
                "huecos_temporales": huecos,
                "mayor_hueco_segundos": max_hueco,
            }
        ]
    )

    tabla.write_csv(CARPETA_TABLAS / "tabla_resumen_estado_bronze_1m.csv")
    return tabla


def construir_tabla_nulos(bronze: pl.DataFrame) -> pl.DataFrame:
    filas = []

    for columna in bronze.columns:
        nulos = bronze.select(pl.col(columna).is_null().sum()).item()
        porcentaje = (nulos / bronze.height) * 100 if bronze.height > 0 else 0.0

        filas.append(
            {
                "dataset": "bronze_crudo_1m",
                "variable": columna,
                "nulos": int(nulos),
                "porcentaje_nulos": porcentaje,
            }
        )

    tabla = pl.DataFrame(filas).sort(
        ["nulos", "variable"],
        descending=[True, False],
    )
    tabla.write_csv(CARPETA_TABLAS / "tabla_nulos_bronze_1m.csv")
    return tabla


def construir_tabla_descriptivos(bronze: pl.DataFrame) -> pl.DataFrame:
    columnas = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "number_of_trades",
        "quote_asset_volume",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
        "rango_hl_abs",
        "rango_hl_pct",
        "cuerpo_abs",
        "cuerpo_pct",
        "return_1m",
        "log_return_1m",
        "abs_log_return_1m",
        "volatilidad_rolling_60m",
    ]
    columnas = [c for c in columnas if c in bronze.columns]

    filas = []

    for columna in columnas:
        serie = bronze.select(pl.col(columna)).drop_nulls()

        if serie.height == 0:
            continue

        filas.extend(
            [
                {
                    "dataset": "bronze_crudo_1m",
                    "variable": columna,
                    "estadistico": "conteo",
                    "valor": float(serie.height),
                },
                {
                    "dataset": "bronze_crudo_1m",
                    "variable": columna,
                    "estadistico": "media",
                    "valor": serie.select(pl.col(columna).mean()).item(),
                },
                {
                    "dataset": "bronze_crudo_1m",
                    "variable": columna,
                    "estadistico": "desviacion_estandar",
                    "valor": serie.select(pl.col(columna).std()).item(),
                },
                {
                    "dataset": "bronze_crudo_1m",
                    "variable": columna,
                    "estadistico": "minimo",
                    "valor": serie.select(pl.col(columna).min()).item(),
                },
                {
                    "dataset": "bronze_crudo_1m",
                    "variable": columna,
                    "estadistico": "percentil_25",
                    "valor": serie.select(pl.col(columna).quantile(0.25)).item(),
                },
                {
                    "dataset": "bronze_crudo_1m",
                    "variable": columna,
                    "estadistico": "mediana",
                    "valor": serie.select(pl.col(columna).median()).item(),
                },
                {
                    "dataset": "bronze_crudo_1m",
                    "variable": columna,
                    "estadistico": "percentil_75",
                    "valor": serie.select(pl.col(columna).quantile(0.75)).item(),
                },
                {
                    "dataset": "bronze_crudo_1m",
                    "variable": columna,
                    "estadistico": "maximo",
                    "valor": serie.select(pl.col(columna).max()).item(),
                },
            ]
        )

    tabla = pl.DataFrame(filas)
    tabla.write_csv(CARPETA_TABLAS / "tabla_descriptivos_largo_bronze_1m.csv")
    return tabla


# =========================================================
# METRICAS DE RUIDO Y OUTLIERS
# =========================================================
def calcular_metricas_ruido(bronze: pl.DataFrame) -> dict:
    return {
        "dataset": "bronze_crudo_1m",
        "media_abs_log_return_1m": bronze.select(
            pl.col("abs_log_return_1m").mean()
        ).item(),
        "mediana_abs_log_return_1m": bronze.select(
            pl.col("abs_log_return_1m").median()
        ).item(),
        "std_log_return_1m": bronze.select(pl.col("log_return_1m").std()).item(),
        "p99_abs_log_return_1m": bronze.select(
            pl.col("abs_log_return_1m").quantile(0.99)
        ).item(),
        "p999_abs_log_return_1m": bronze.select(
            pl.col("abs_log_return_1m").quantile(0.999)
        ).item(),
        "media_rango_hl_pct": bronze.select(pl.col("rango_hl_pct").mean()).item(),
        "p99_rango_hl_pct": bronze.select(pl.col("rango_hl_pct").quantile(0.99)).item(),
        "media_volatilidad_rolling_60m": bronze.select(
            pl.col("volatilidad_rolling_60m").mean()
        ).item(),
    }


def construir_tabla_metricas_ruido(bronze: pl.DataFrame) -> pl.DataFrame:
    tabla = pl.DataFrame([calcular_metricas_ruido(bronze)])
    tabla.write_csv(CARPETA_TABLAS / "tabla_metricas_ruido_bronze_1m.csv")
    return tabla


def calcular_outliers_iqr(df: pl.DataFrame, columna: str) -> dict:
    serie = df.select(pl.col(columna)).drop_nulls()

    if serie.height == 0:
        return {
            "variable": columna,
            "q1": None,
            "q3": None,
            "iqr": None,
            "limite_inferior": None,
            "limite_superior": None,
            "cantidad_outliers": 0,
            "porcentaje_outliers": 0.0,
        }

    q1 = serie.select(pl.col(columna).quantile(0.25)).item()
    q3 = serie.select(pl.col(columna).quantile(0.75)).item()
    iqr = q3 - q1
    lim_inf = q1 - 1.5 * iqr
    lim_sup = q3 + 1.5 * iqr

    cantidad = df.filter(
        (pl.col(columna) < lim_inf) | (pl.col(columna) > lim_sup)
    ).height

    porcentaje = (cantidad / df.height) * 100 if df.height > 0 else 0.0

    return {
        "variable": columna,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "limite_inferior": lim_inf,
        "limite_superior": lim_sup,
        "cantidad_outliers": cantidad,
        "porcentaje_outliers": porcentaje,
    }


def construir_tabla_outliers(bronze: pl.DataFrame) -> pl.DataFrame:
    variables = [
        "volume",
        "number_of_trades",
        "rango_hl_pct",
        "log_return_1m",
        "abs_log_return_1m",
        "volatilidad_rolling_60m",
    ]

    filas = []

    for variable in variables:
        fila = calcular_outliers_iqr(bronze, variable)
        fila["dataset"] = "bronze_crudo_1m"
        filas.append(fila)

    tabla = pl.DataFrame(filas).select(
        [
            "dataset",
            "variable",
            "q1",
            "q3",
            "iqr",
            "limite_inferior",
            "limite_superior",
            "cantidad_outliers",
            "porcentaje_outliers",
        ]
    )
    tabla.write_csv(CARPETA_TABLAS / "tabla_outliers_bronze_1m.csv")
    return tabla


# =========================================================
# TABLAS EXPLORATORIAS PARA TABLEAU
# =========================================================
def construir_tabla_ruido_mensual(bronze: pl.DataFrame) -> pl.DataFrame:
    mensual = (
        bronze.group_by_dynamic(
            index_column="open_datetime_utc",
            every="1mo",
            period="1mo",
            label="left",
            closed="left",
            start_by="window",
        )
        .agg(
            [
                pl.col("close").mean().alias("close_promedio_mensual"),
                pl.col("close").min().alias("close_minimo_mensual"),
                pl.col("close").max().alias("close_maximo_mensual"),
                pl.col("log_return_1m").std().alias("volatilidad_1m_mensual"),
                pl.col("abs_log_return_1m").mean().alias("ruido_abs_promedio_mensual"),
                pl.col("rango_hl_pct").mean().alias("rango_hl_pct_promedio_mensual"),
                pl.col("volume").mean().alias("volume_promedio_mensual"),
                pl.col("number_of_trades").mean().alias("trades_promedio_mensual"),
                pl.len().alias("filas_mes"),
            ]
        )
        .sort("open_datetime_utc")
        .with_columns(pl.col("open_datetime_utc").dt.strftime("%Y-%m").alias("periodo"))
    )

    mensual.write_csv(CARPETA_TABLAS / "tabla_ruido_mensual_bronze_1m.csv")
    return mensual


def construir_top_meses_ruidosos_y_estables(
    mensual: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    top_ruidosos = (
        mensual.filter(pl.col("volatilidad_1m_mensual").is_not_null())
        .sort("volatilidad_1m_mensual", descending=True)
        .select(
            [
                "periodo",
                "close_promedio_mensual",
                "close_minimo_mensual",
                "close_maximo_mensual",
                "volatilidad_1m_mensual",
                "ruido_abs_promedio_mensual",
                "rango_hl_pct_promedio_mensual",
                "volume_promedio_mensual",
                "trades_promedio_mensual",
                "filas_mes",
            ]
        )
        .head(10)
    )

    top_estables = (
        mensual.filter(pl.col("volatilidad_1m_mensual").is_not_null())
        .sort("volatilidad_1m_mensual", descending=False)
        .select(
            [
                "periodo",
                "close_promedio_mensual",
                "close_minimo_mensual",
                "close_maximo_mensual",
                "volatilidad_1m_mensual",
                "ruido_abs_promedio_mensual",
                "rango_hl_pct_promedio_mensual",
                "volume_promedio_mensual",
                "trades_promedio_mensual",
                "filas_mes",
            ]
        )
        .head(10)
    )

    top_ruidosos.write_csv(
        CARPETA_TABLAS / "tabla_top_10_meses_mas_ruidosos_bronze_1m.csv"
    )
    top_estables.write_csv(
        CARPETA_TABLAS / "tabla_top_10_meses_mas_estables_bronze_1m.csv"
    )

    return top_ruidosos, top_estables


def construir_top_periodos_close_mas_bajos_y_altos(
    mensual: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    top_bajos = (
        mensual.filter(pl.col("close_promedio_mensual").is_not_null())
        .sort("close_promedio_mensual", descending=False)
        .select(
            [
                "periodo",
                "close_promedio_mensual",
                "close_minimo_mensual",
                "close_maximo_mensual",
                "volatilidad_1m_mensual",
                "ruido_abs_promedio_mensual",
                "volume_promedio_mensual",
                "trades_promedio_mensual",
                "filas_mes",
            ]
        )
        .head(10)
    )

    top_altos = (
        mensual.filter(pl.col("close_promedio_mensual").is_not_null())
        .sort("close_promedio_mensual", descending=True)
        .select(
            [
                "periodo",
                "close_promedio_mensual",
                "close_minimo_mensual",
                "close_maximo_mensual",
                "volatilidad_1m_mensual",
                "ruido_abs_promedio_mensual",
                "volume_promedio_mensual",
                "trades_promedio_mensual",
                "filas_mes",
            ]
        )
        .head(10)
    )

    top_bajos.write_csv(
        CARPETA_TABLAS / "tabla_top_10_periodos_close_mas_bajos_bronze_1m.csv"
    )
    top_altos.write_csv(
        CARPETA_TABLAS / "tabla_top_10_periodos_close_mas_altos_bronze_1m.csv"
    )

    return top_bajos, top_altos


def construir_tabla_correlacion(
    bronze: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    variables = [c for c in COLUMNAS_BASE_CORRELACION if c in bronze.columns]
    filas_largas = []

    for var_fila in variables:
        for var_columna in variables:
            if var_fila == var_columna:
                correlacion = 1.0
            else:
                correlacion = bronze.select(pl.corr(var_fila, var_columna)).item()

            filas_largas.append(
                {
                    "dataset": "bronze_crudo_1m",
                    "variable_fila": var_fila,
                    "variable_columna": var_columna,
                    "correlacion_pearson": correlacion,
                }
            )

    tabla_larga = pl.DataFrame(filas_largas)
    tabla_larga.write_csv(CARPETA_TABLAS / "tabla_correlacion_larga_bronze_1m.csv")

    filas_matriz = []

    for var_fila in variables:
        fila = {"variable": var_fila}
        for var_columna in variables:
            valor = (
                tabla_larga.filter(
                    (pl.col("variable_fila") == var_fila)
                    & (pl.col("variable_columna") == var_columna)
                )
                .select("correlacion_pearson")
                .item()
            )
            fila[var_columna] = valor
        filas_matriz.append(fila)

    tabla_matriz = pl.DataFrame(filas_matriz)
    tabla_matriz.write_csv(CARPETA_TABLAS / "tabla_correlacion_matriz_bronze_1m.csv")

    return tabla_larga, tabla_matriz


def construir_tabla_muestra_dispersion(bronze: pl.DataFrame) -> pl.DataFrame:
    tabla = (
        bronze.with_row_index("idx")
        .filter((pl.col("idx") % 180) == 0)
        .select(
            [
                "open_datetime_utc",
                "periodo_mes",
                "close",
                "volume",
                "number_of_trades",
                "quote_asset_volume",
                "abs_log_return_1m",
                "rango_hl_pct",
                "volatilidad_rolling_60m",
            ]
        )
        .drop_nulls()
    )

    tabla.write_csv(CARPETA_TABLAS / "tabla_muestra_dispersion_bronze_1m.csv")
    return tabla


def construir_tabla_top_eventos_extremos(bronze: pl.DataFrame) -> pl.DataFrame:
    tabla = (
        bronze.filter(pl.col("abs_log_return_1m").is_not_null())
        .select(
            [
                "open_datetime_utc",
                "periodo_mes",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "number_of_trades",
                "rango_hl_pct",
                "cuerpo_pct",
                "log_return_1m",
                "abs_log_return_1m",
                "volatilidad_rolling_60m",
            ]
        )
        .sort("abs_log_return_1m", descending=True)
        .head(100)
    )

    tabla.write_csv(CARPETA_TABLAS / "tabla_top_100_eventos_extremos_bronze_1m.csv")
    return tabla


def construir_tabla_eventos_extremos_mensual(bronze: pl.DataFrame) -> pl.DataFrame:
    umbral = bronze.select(pl.col("abs_log_return_1m").quantile(0.99)).item()

    tabla = (
        bronze.filter(pl.col("abs_log_return_1m").is_not_null())
        .with_columns(
            (pl.col("abs_log_return_1m") >= umbral)
            .cast(pl.Int8)
            .alias("es_evento_extremo")
        )
        .group_by("periodo_mes")
        .agg(
            [
                pl.sum("es_evento_extremo").alias("cantidad_eventos_extremos"),
                pl.len().alias("filas_periodo"),
                pl.col("abs_log_return_1m").mean().alias("abs_log_return_promedio"),
                pl.col("volatilidad_rolling_60m")
                .mean()
                .alias("volatilidad_rolling_60m_promedio"),
            ]
        )
        .with_columns(
            (pl.col("cantidad_eventos_extremos") / pl.col("filas_periodo") * 100).alias(
                "porcentaje_eventos_extremos"
            )
        )
        .sort("periodo_mes")
    )

    tabla.write_csv(CARPETA_TABLAS / "tabla_eventos_extremos_mensual_bronze_1m.csv")
    return tabla


def construir_tabla_histogramas(bronze: pl.DataFrame) -> pl.DataFrame:
    filas = []

    for variable in COLUMNAS_HISTOGRAMA:
        if variable not in bronze.columns:
            continue

        valores = obtener_valores_muestreados(bronze, variable, salto=10)
        valores = valores[np.isfinite(valores)]

        if valores.size == 0:
            continue

        valor_min = float(np.min(valores))
        valor_max = float(np.max(valores))

        if valor_min == valor_max:
            filas.append(
                {
                    "dataset": "bronze_crudo_1m",
                    "variable": variable,
                    "bin_id": 1,
                    "limite_inferior_bin": valor_min,
                    "limite_superior_bin": valor_max,
                    "centro_bin": valor_min,
                    "frecuencia": int(valores.size),
                    "porcentaje_frecuencia": 100.0,
                    "total_muestra": int(valores.size),
                    "salto_muestreo": 10,
                }
            )
            continue

        hist, bordes = np.histogram(valores, bins=50)
        total = int(hist.sum())

        for i in range(len(hist)):
            frecuencia = int(hist[i])
            lim_inf = float(bordes[i])
            lim_sup = float(bordes[i + 1])
            centro = (lim_inf + lim_sup) / 2.0
            porcentaje = (frecuencia / total * 100) if total > 0 else 0.0

            filas.append(
                {
                    "dataset": "bronze_crudo_1m",
                    "variable": variable,
                    "bin_id": i + 1,
                    "limite_inferior_bin": lim_inf,
                    "limite_superior_bin": lim_sup,
                    "centro_bin": centro,
                    "frecuencia": frecuencia,
                    "porcentaje_frecuencia": porcentaje,
                    "total_muestra": total,
                    "salto_muestreo": 10,
                }
            )

    tabla = pl.DataFrame(filas)
    tabla.write_csv(CARPETA_TABLAS / "tabla_histogramas_bronze_1m.csv")
    return tabla


def construir_tabla_boxplot(bronze: pl.DataFrame) -> pl.DataFrame:
    partes = []

    for variable in COLUMNAS_BOXPLOT:
        if variable not in bronze.columns:
            continue

        serie_completa = bronze.select(pl.col(variable)).drop_nulls()

        if serie_completa.height == 0:
            continue

        q1 = serie_completa.select(pl.col(variable).quantile(0.25)).item()
        mediana = serie_completa.select(pl.col(variable).median()).item()
        q3 = serie_completa.select(pl.col(variable).quantile(0.75)).item()
        valor_min = serie_completa.select(pl.col(variable).min()).item()
        valor_max = serie_completa.select(pl.col(variable).max()).item()

        iqr = q3 - q1
        limite_inferior_boxplot = q1 - 1.5 * iqr
        limite_superior_boxplot = q3 + 1.5 * iqr

        muestra = (
            bronze.with_row_index("idx")
            .filter(pl.col(variable).is_not_null() & ((pl.col("idx") % 60) == 0))
            .select(["idx", variable])
        )

        if muestra.height == 0:
            continue

        parte = (
            muestra.with_columns(
                [
                    pl.lit("bronze_crudo_1m").alias("dataset"),
                    pl.lit(variable).alias("variable"),
                    pl.lit(float(q1)).alias("q1"),
                    pl.lit(float(mediana)).alias("mediana"),
                    pl.lit(float(q3)).alias("q3"),
                    pl.lit(float(iqr)).alias("iqr"),
                    pl.lit(float(limite_inferior_boxplot)).alias(
                        "limite_inferior_boxplot"
                    ),
                    pl.lit(float(limite_superior_boxplot)).alias(
                        "limite_superior_boxplot"
                    ),
                    pl.lit(float(valor_min)).alias("valor_minimo_real"),
                    pl.lit(float(valor_max)).alias("valor_maximo_real"),
                    pl.lit(int(muestra.height)).alias("total_muestra_boxplot"),
                    pl.lit(60).alias("salto_muestreo"),
                    (
                        (pl.col(variable) < limite_inferior_boxplot)
                        | (pl.col(variable) > limite_superior_boxplot)
                    )
                    .cast(pl.Int8)
                    .alias("es_outlier_boxplot"),
                ]
            )
            .rename({"idx": "orden_muestra", variable: "valor"})
            .select(
                [
                    "dataset",
                    "variable",
                    "orden_muestra",
                    "valor",
                    "q1",
                    "mediana",
                    "q3",
                    "iqr",
                    "limite_inferior_boxplot",
                    "limite_superior_boxplot",
                    "valor_minimo_real",
                    "valor_maximo_real",
                    "es_outlier_boxplot",
                    "total_muestra_boxplot",
                    "salto_muestreo",
                ]
            )
        )

        partes.append(parte)

    tabla = pl.concat(partes, how="vertical_relaxed") if partes else pl.DataFrame()
    tabla.write_csv(CARPETA_TABLAS / "tabla_boxplot_bronze_1m.csv")
    return tabla


def construir_tabla_series_muestreadas(bronze: pl.DataFrame) -> pl.DataFrame:
    base = (
        bronze.with_row_index("idx")
        .filter((pl.col("idx") % 240) == 0)
        .select(
            [
                "idx",
                "open_datetime_utc",
                "fecha",
                "periodo_mes",
                "año",
                "mes",
                *[c for c in COLUMNAS_SERIES_MUESTREADAS if c in bronze.columns],
            ]
        )
    )

    partes = []

    for variable in COLUMNAS_SERIES_MUESTREADAS:
        if variable not in base.columns:
            continue

        parte = (
            base.select(
                [
                    "idx",
                    "open_datetime_utc",
                    "fecha",
                    "periodo_mes",
                    "año",
                    "mes",
                    pl.col(variable).alias("valor"),
                ]
            )
            .drop_nulls()
            .with_columns(
                [
                    pl.lit("bronze_crudo_1m").alias("dataset"),
                    pl.lit(variable).alias("variable"),
                    pl.lit(240).alias("salto_muestreo"),
                ]
            )
            .rename({"idx": "orden_muestra"})
            .select(
                [
                    "dataset",
                    "variable",
                    "orden_muestra",
                    "open_datetime_utc",
                    "fecha",
                    "periodo_mes",
                    "año",
                    "mes",
                    "valor",
                    "salto_muestreo",
                ]
            )
        )

        partes.append(parte)

    tabla = pl.concat(partes, how="vertical_relaxed") if partes else pl.DataFrame()
    tabla.write_csv(CARPETA_TABLAS / "tabla_series_muestreadas_bronze_1m.csv")
    return tabla


# =========================================================
# GRAFICOS
# =========================================================
def grafico_close_1m_muestreado(bronze: pl.DataFrame) -> None:
    muestra = (
        bronze.with_row_index("idx")
        .filter((pl.col("idx") % 240) == 0)
        .select(["open_datetime_utc", "close"])
    )

    x = muestra["open_datetime_utc"].to_list()
    y = muestra["close"].to_list()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(x, y)
    ax.set_title("serie_temporal_close_bronze_crudo_1m_muestreo_240m")
    ax.set_xlabel("tiempo")
    ax.set_ylabel("precio_cierre")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    guardar_figura("fig_01_serie_close_bronze_1m_muestreada.png")


def grafico_hist_close(bronze: pl.DataFrame) -> None:
    valores = obtener_valores_muestreados(bronze, "close", salto=10)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(valores, bins=60)
    ax.set_title("distribucion_close_bronze_crudo_1m")
    ax.set_xlabel("close")
    ax.set_ylabel("frecuencia")
    guardar_figura("fig_02_hist_close_bronze_1m.png")


def grafico_hist_volume(bronze: pl.DataFrame) -> None:
    valores = obtener_valores_muestreados(bronze, "volume", salto=10)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(valores, bins=60)
    ax.set_title("distribucion_volume_bronze_crudo_1m")
    ax.set_xlabel("volume")
    ax.set_ylabel("frecuencia")
    guardar_figura("fig_03_hist_volume_bronze_1m.png")


def grafico_hist_log_return(bronze: pl.DataFrame) -> None:
    valores = obtener_valores_muestreados(bronze, "log_return_1m", salto=10)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(valores, bins=80)
    ax.set_title("distribucion_log_return_1m_bronze_crudo")
    ax.set_xlabel("log_return_1m")
    ax.set_ylabel("frecuencia")
    guardar_figura("fig_04_hist_log_return_bronze_1m.png")


def grafico_hist_number_of_trades(bronze: pl.DataFrame) -> None:
    valores = obtener_valores_muestreados(bronze, "number_of_trades", salto=10)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(valores, bins=60)
    ax.set_title("distribucion_number_of_trades_bronze_crudo_1m")
    ax.set_xlabel("number_of_trades")
    ax.set_ylabel("frecuencia")
    guardar_figura("fig_05_hist_number_of_trades_bronze_1m.png")


def grafico_boxplot_log_return(bronze: pl.DataFrame) -> None:
    valores = obtener_valores_muestreados(bronze, "log_return_1m", salto=10)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot([valores], tick_labels=["log_return_1m"])
    ax.set_title("boxplot_log_return_1m_bronze_crudo")
    ax.set_ylabel("log_return_1m")
    guardar_figura("fig_06_boxplot_log_return_bronze_1m.png")


def grafico_ruido_mensual(mensual: pl.DataFrame) -> None:
    x = mensual["open_datetime_utc"].to_list()
    y = mensual["volatilidad_1m_mensual"].to_list()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(x, y)
    ax.set_title("volatilidad_mensual_log_return_1m_bronze_crudo")
    ax.set_xlabel("mes")
    ax.set_ylabel("volatilidad_1m_mensual")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    guardar_figura("fig_07_volatilidad_mensual_bronze_1m.png")


def grafico_top_ruidosos(top_ruidosos: pl.DataFrame) -> None:
    x = top_ruidosos["periodo"].to_list()
    y = top_ruidosos["volatilidad_1m_mensual"].to_list()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x, y)
    ax.set_title("top_10_meses_mas_ruidosos_bronze_crudo_1m")
    ax.set_xlabel("periodo")
    ax.set_ylabel("volatilidad_1m_mensual")
    plt.xticks(rotation=45)
    guardar_figura("fig_08_top_10_meses_mas_ruidosos_bronze_1m.png")


def grafico_top_estables(top_estables: pl.DataFrame) -> None:
    x = top_estables["periodo"].to_list()
    y = top_estables["volatilidad_1m_mensual"].to_list()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x, y)
    ax.set_title("top_10_meses_mas_estables_bronze_crudo_1m")
    ax.set_xlabel("periodo")
    ax.set_ylabel("volatilidad_1m_mensual")
    plt.xticks(rotation=45)
    guardar_figura("fig_09_top_10_meses_mas_estables_bronze_1m.png")


def grafico_boxplot_rango_hl_pct(bronze: pl.DataFrame) -> None:
    valores = obtener_valores_muestreados(bronze, "rango_hl_pct", salto=10)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot([valores], tick_labels=["rango_hl_pct"])
    ax.set_title("boxplot_rango_hl_pct_bronze_crudo_1m")
    ax.set_ylabel("rango_hl_pct")
    guardar_figura("fig_10_boxplot_rango_hl_pct_bronze_1m.png")


def grafico_dispersion_abs_return_vs_volume(bronze: pl.DataFrame) -> None:
    muestra = (
        bronze.with_row_index("idx")
        .filter((pl.col("idx") % 120) == 0)
        .select(["abs_log_return_1m", "volume"])
        .drop_nulls()
    )

    x = muestra["abs_log_return_1m"].to_numpy()
    y = muestra["volume"].to_numpy()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(x, y, s=8, alpha=0.35)
    ax.set_title("dispersion_abs_log_return_1m_vs_volume_bronze_crudo")
    ax.set_xlabel("abs_log_return_1m")
    ax.set_ylabel("volume")
    guardar_figura("fig_11_dispersion_abs_return_vs_volume_bronze_1m.png")


def grafico_dispersion_close_vs_volume(bronze: pl.DataFrame) -> None:
    muestra = (
        bronze.with_row_index("idx")
        .filter((pl.col("idx") % 180) == 0)
        .select(["close", "volume"])
        .drop_nulls()
    )

    x = muestra["close"].to_numpy()
    y = muestra["volume"].to_numpy()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(x, y, s=8, alpha=0.30)
    ax.set_title("dispersion_close_vs_volume_bronze_crudo_1m")
    ax.set_xlabel("close")
    ax.set_ylabel("volume")
    guardar_figura("fig_12_dispersion_close_vs_volume_bronze_1m.png")


def grafico_dispersion_trades_vs_volume(bronze: pl.DataFrame) -> None:
    muestra = (
        bronze.with_row_index("idx")
        .filter((pl.col("idx") % 180) == 0)
        .select(["number_of_trades", "volume"])
        .drop_nulls()
    )

    x = muestra["number_of_trades"].to_numpy()
    y = muestra["volume"].to_numpy()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(x, y, s=8, alpha=0.30)
    ax.set_title("dispersion_number_of_trades_vs_volume_bronze_crudo_1m")
    ax.set_xlabel("number_of_trades")
    ax.set_ylabel("volume")
    guardar_figura("fig_13_dispersion_trades_vs_volume_bronze_1m.png")


def grafico_volatilidad_rolling(bronze: pl.DataFrame) -> None:
    muestra = (
        bronze.with_row_index("idx")
        .filter((pl.col("idx") % 240) == 0)
        .select(["open_datetime_utc", "volatilidad_rolling_60m"])
        .drop_nulls()
    )

    x = muestra["open_datetime_utc"].to_list()
    y = muestra["volatilidad_rolling_60m"].to_list()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(x, y)
    ax.set_title("serie_volatilidad_rolling_60m_bronze_crudo_1m")
    ax.set_xlabel("tiempo")
    ax.set_ylabel("volatilidad_rolling_60m")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    guardar_figura("fig_14_volatilidad_rolling_60m_bronze_1m.png")


def grafico_eventos_extremos_mensuales(tabla_eventos_mensual: pl.DataFrame) -> None:
    x = tabla_eventos_mensual["periodo_mes"].to_list()
    y = tabla_eventos_mensual["cantidad_eventos_extremos"].to_list()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x, y)
    ax.set_title("eventos_extremos_mensuales_abs_log_return_1m_bronze_crudo")
    ax.set_xlabel("periodo_mes")
    ax.set_ylabel("cantidad_eventos_extremos")
    plt.xticks(rotation=45)
    guardar_figura("fig_15_eventos_extremos_mensuales_bronze_1m.png")


def grafico_matriz_correlacion(
    tabla_matriz: pl.DataFrame, nombre_figura: str, titulo: str
) -> None:
    etiquetas = tabla_matriz["variable"].to_list()
    valores = np.array(tabla_matriz.drop("variable").to_numpy(), dtype=float)

    fig, ax = plt.subplots(figsize=(11, 9))
    imagen = ax.imshow(valores, vmin=-1, vmax=1, aspect="auto")
    ax.set_title(titulo)
    ax.set_xticks(range(len(etiquetas)))
    ax.set_yticks(range(len(etiquetas)))
    ax.set_xticklabels(etiquetas, rotation=45, ha="right")
    ax.set_yticklabels(etiquetas)

    for i in range(valores.shape[0]):
        for j in range(valores.shape[1]):
            valor = valores[i, j]
            texto = "nan" if np.isnan(valor) else f"{valor:.2f}"
            ax.text(j, i, texto, ha="center", va="center", fontsize=8)

    fig.colorbar(imagen, ax=ax, fraction=0.046, pad=0.04)
    guardar_figura(nombre_figura)


def grafico_top_periodos_close_mas_bajos(top_bajos: pl.DataFrame) -> None:
    x = top_bajos["periodo"].to_list()
    y = top_bajos["close_promedio_mensual"].to_list()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x, y)
    ax.set_title("top_10_periodos_close_promedio_mas_bajos_bronze_1m")
    ax.set_xlabel("periodo")
    ax.set_ylabel("close_promedio_mensual")
    plt.xticks(rotation=45)
    guardar_figura("fig_17_top_10_periodos_close_mas_bajos_bronze_1m.png")


def grafico_top_periodos_close_mas_altos(top_altos: pl.DataFrame) -> None:
    x = top_altos["periodo"].to_list()
    y = top_altos["close_promedio_mensual"].to_list()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x, y)
    ax.set_title("top_10_periodos_close_promedio_mas_altos_bronze_1m")
    ax.set_xlabel("periodo")
    ax.set_ylabel("close_promedio_mensual")
    plt.xticks(rotation=45)
    guardar_figura("fig_18_top_10_periodos_close_mas_altos_bronze_1m.png")


# =========================================================
# RESUMEN NARRATIVO
# =========================================================
def guardar_resumen_narrativo(
    tabla_estado: pl.DataFrame,
    tabla_metricas_ruido: pl.DataFrame,
    tabla_outliers: pl.DataFrame,
    top_ruidosos: pl.DataFrame,
    top_estables: pl.DataFrame,
    top_bajos: pl.DataFrame,
    top_altos: pl.DataFrame,
    tabla_correlacion_larga: pl.DataFrame,
) -> None:
    estado = tabla_estado.to_dicts()[0]
    ruido = tabla_metricas_ruido.to_dicts()[0]

    top_corr = (
        tabla_correlacion_larga.filter(
            pl.col("variable_fila") < pl.col("variable_columna")
        )
        .with_columns(pl.col("correlacion_pearson").abs().alias("abs_corr"))
        .sort("abs_corr", descending=True)
        .head(5)
    )

    lineas = []
    lineas.append("RESUMEN DEL ANALISIS EXPLORATORIO DE LA CAPA BRONZE 1 MINUTO")
    lineas.append("ANALISIS DEL DATASET ORIGINAL CRUDO ANTES DEL PROCESAMIENTO")
    lineas.append("=" * 70)
    lineas.append(f"Fecha de ejecución: {datetime.now().isoformat(timespec='seconds')}")
    lineas.append("")
    lineas.append("1. ESTADO GENERAL DEL DATASET")
    lineas.append(
        f"- El dataset Bronze contiene {estado['filas']:,} filas y {estado['columnas']} columnas."
    )
    lineas.append(
        f"- El rango temporal disponible va desde {estado['fecha_minima']} hasta {estado['fecha_maxima']}."
    )
    lineas.append(
        f"- Se identificaron {estado['duplicados_por_minuto']:,} duplicados por minuto."
    )
    lineas.append(
        f"- Se detectaron {estado['huecos_temporales']:,} huecos temporales; el mayor hueco observado fue de {estado['mayor_hueco_segundos']} segundos."
    )
    lineas.append("")
    lineas.append("2. HALLAZGOS DE RUIDO Y VOLATILIDAD")
    lineas.append(
        f"- La media de abs_log_return_1m es {ruido['media_abs_log_return_1m']:.6f}."
    )
    lineas.append(
        f"- La desviación estándar de log_return_1m es {ruido['std_log_return_1m']:.6f}."
    )
    lineas.append(
        f"- El percentil 99 de abs_log_return_1m alcanza {ruido['p99_abs_log_return_1m']:.6f}, lo que evidencia movimientos extremos de corta duración."
    )
    lineas.append(
        f"- El percentil 99 de rango_hl_pct es {ruido['p99_rango_hl_pct']:.6f}, lo que confirma oscilaciones intravela relevantes en la frecuencia de 1 minuto."
    )
    lineas.append("")
    lineas.append("3. VARIABLES CON MAYOR PRESENCIA DE OUTLIERS")
    for fila in tabla_outliers.iter_rows(named=True):
        lineas.append(
            f"- {fila['variable']}: {fila['cantidad_outliers']:,} outliers ({fila['porcentaje_outliers']:.2f}%)."
        )
    lineas.append("")
    lineas.append("4. CORRELACIONES MAS RELEVANTES")
    for fila in top_corr.iter_rows(named=True):
        lineas.append(
            f"- {fila['variable_fila']} vs {fila['variable_columna']}: correlacion={fila['correlacion_pearson']:.4f}"
        )
    lineas.append("")
    lineas.append("5. MESES MAS RUIDOSOS")
    for fila in top_ruidosos.iter_rows(named=True):
        lineas.append(
            f"- {fila['periodo']}: volatilidad_1m_mensual={fila['volatilidad_1m_mensual']:.6f}, ruido_abs_promedio={fila['ruido_abs_promedio_mensual']:.6f}"
        )
    lineas.append("")
    lineas.append("6. MESES MAS ESTABLES")
    for fila in top_estables.iter_rows(named=True):
        lineas.append(
            f"- {fila['periodo']}: volatilidad_1m_mensual={fila['volatilidad_1m_mensual']:.6f}, ruido_abs_promedio={fila['ruido_abs_promedio_mensual']:.6f}"
        )
    lineas.append("")
    lineas.append("7. PERIODOS CON CLOSE PROMEDIO MAS BAJO")
    for fila in top_bajos.iter_rows(named=True):
        lineas.append(
            f"- {fila['periodo']}: close_promedio_mensual={fila['close_promedio_mensual']:.6f}, close_minimo_mensual={fila['close_minimo_mensual']:.6f}"
        )
    lineas.append("")
    lineas.append("8. PERIODOS CON CLOSE PROMEDIO MAS ALTO")
    for fila in top_altos.iter_rows(named=True):
        lineas.append(
            f"- {fila['periodo']}: close_promedio_mensual={fila['close_promedio_mensual']:.6f}, close_maximo_mensual={fila['close_maximo_mensual']:.6f}"
        )
    lineas.append("")
    lineas.append("9. INTERPRETACION GENERAL")
    lineas.append(
        "- El análisis del dataset original en su frecuencia de 1 minuto muestra una estructura temporal útil para modelado, pero también evidencia ruido de alta frecuencia, heterocedasticidad y colas pesadas."
    )
    lineas.append(
        "- La distribución del volumen y del número de transacciones presenta asimetría positiva, lo que sugiere concentración de observaciones en niveles bajos y episodios puntuales de actividad extraordinaria."
    )
    lineas.append(
        "- La matriz de correlación confirma relaciones fuertes entre variables de precio y relaciones moderadas entre actividad de mercado, volumen y episodios de volatilidad."
    )
    lineas.append(
        "- La identificación de periodos con close promedio más bajos y más altos ayuda a contextualizar los cambios de régimen de precio del mercado dentro del horizonte histórico analizado."
    )
    lineas.append(
        "- La presencia de valores atípicos y movimientos extremos justifica el tratamiento posterior del dataset antes de entrenar modelos predictivos."
    )
    lineas.append(
        "- En términos metodológicos, este diagnóstico respalda la necesidad de depuración, tipificación y transformación temporal posteriores para construir una base analítica más estable."
    )
    lineas.append("=" * 70)

    RUTA_RESUMEN.write_text("\n".join(lineas), encoding="utf-8")


# =========================================================
# FUNCION PRINCIPAL
# =========================================================
def main() -> None:
    bronze = cargar_bronze()

    print("Generando tablas del estado del dataset Bronze...")
    tabla_estado = construir_tabla_resumen_estado(bronze)
    tabla_nulos = construir_tabla_nulos(bronze)
    tabla_descriptivos = construir_tabla_descriptivos(bronze)

    print("Generando métricas de ruido, outliers y tablas para Tableau...")
    tabla_metricas_ruido = construir_tabla_metricas_ruido(bronze)
    tabla_outliers = construir_tabla_outliers(bronze)
    tabla_ruido_mensual = construir_tabla_ruido_mensual(bronze)
    top_ruidosos, top_estables = construir_top_meses_ruidosos_y_estables(
        tabla_ruido_mensual
    )
    top_bajos, top_altos = construir_top_periodos_close_mas_bajos_y_altos(
        tabla_ruido_mensual
    )
    tabla_correlacion_larga, tabla_correlacion_matriz = construir_tabla_correlacion(
        bronze
    )
    tabla_muestra_dispersion = construir_tabla_muestra_dispersion(bronze)
    tabla_top_eventos = construir_tabla_top_eventos_extremos(bronze)
    tabla_eventos_extremos_mensual = construir_tabla_eventos_extremos_mensual(bronze)
    tabla_histogramas = construir_tabla_histogramas(bronze)
    tabla_boxplot = construir_tabla_boxplot(bronze)
    tabla_series_muestreadas = construir_tabla_series_muestreadas(bronze)

    print("Generando gráficas...")
    grafico_close_1m_muestreado(bronze)
    grafico_hist_close(bronze)
    grafico_hist_volume(bronze)
    grafico_hist_log_return(bronze)
    grafico_hist_number_of_trades(bronze)
    grafico_boxplot_log_return(bronze)
    grafico_ruido_mensual(tabla_ruido_mensual)
    grafico_top_ruidosos(top_ruidosos)
    grafico_top_estables(top_estables)
    grafico_boxplot_rango_hl_pct(bronze)
    grafico_dispersion_abs_return_vs_volume(bronze)
    grafico_dispersion_close_vs_volume(bronze)
    grafico_dispersion_trades_vs_volume(bronze)
    grafico_volatilidad_rolling(bronze)
    grafico_eventos_extremos_mensuales(tabla_eventos_extremos_mensual)
    grafico_matriz_correlacion(
        tabla_correlacion_matriz,
        "fig_16_matriz_correlacion_bronze_1m.png",
        "matriz_correlacion_bronze_crudo_1m",
    )
    grafico_top_periodos_close_mas_bajos(top_bajos)
    grafico_top_periodos_close_mas_altos(top_altos)

    guardar_resumen_narrativo(
        tabla_estado=tabla_estado,
        tabla_metricas_ruido=tabla_metricas_ruido,
        tabla_outliers=tabla_outliers,
        top_ruidosos=top_ruidosos,
        top_estables=top_estables,
        top_bajos=top_bajos,
        top_altos=top_altos,
        tabla_correlacion_larga=tabla_correlacion_larga,
    )

    _ = tabla_nulos
    _ = tabla_descriptivos
    _ = tabla_muestra_dispersion
    _ = tabla_top_eventos
    _ = tabla_histogramas
    _ = tabla_boxplot
    _ = tabla_series_muestreadas

    print("=" * 70)
    print("ANALISIS BRONZE TERMINADO")
    print(f"Tablas guardadas en:  {CARPETA_TABLAS}")
    print(f"Figuras guardadas en: {CARPETA_FIGURAS}")
    print(f"Resumen guardado en:  {RUTA_RESUMEN}")
    print("=" * 70)


if __name__ == "__main__":
    main()
