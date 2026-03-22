from __future__ import annotations  # Permite usar anotaciones modernas de tipos.

from datetime import datetime  # Permite registrar fecha y hora del análisis.
from math import ceil  # Permite calcular el salto de muestreo.
from pathlib import Path  # Permite manejar rutas de archivos y carpetas.
from typing import Any  # Permite tipar conversiones seguras desde Polars.

import matplotlib.dates as mdates  # Permite formatear fechas en gráficos.
import matplotlib.pyplot as plt  # Librería para generar figuras PNG.
import numpy as np  # Librería numérica para histogramas y matrices.
import polars as pl  # Librería principal para análisis tabular.


# =========================================================
# CONFIGURACION GENERAL
# =========================================================
PROYECTO_ROOT = Path(__file__).resolve().parent.parent  # Raíz del proyecto.

RUTA_SILVER = (  # Ruta obligatoria del archivo Silver.
    PROYECTO_ROOT
    / "data"
    / "silver"
    / "spot"
    / "BTCUSDT"
    / "1m"
    / "btcusdt_spot_1m_silver_2019_2026.parquet"
)

CARPETA_REPORTES = (  # Carpeta principal del análisis Silver.
    PROYECTO_ROOT / "reports" / "analisis_silver_1m"
)
CARPETA_TABLAS = CARPETA_REPORTES / "tablas"  # Carpeta de tablas CSV.
CARPETA_FIGURAS = CARPETA_REPORTES / "figuras"  # Carpeta de figuras PNG.
RUTA_RESUMEN = CARPETA_REPORTES / "resumen_analisis.txt"  # Resumen narrativo.

MAX_PUNTOS_SERIES = 15_000  # Máximo de puntos para series temporales muestreadas.
MAX_PUNTOS_SCATTER = 20_000  # Máximo de puntos para dispersiones.
MAX_PUNTOS_BOXPLOT = 50_000  # Máximo de puntos para boxplots.
BINS_HISTOGRAMA = 50  # Número de bins para histogramas.
CUANTIL_EVENTO_EXTREMO = 0.995  # Percentil global para eventos extremos.

COLUMNAS_BASE_REQUERIDAS = [  # Columnas mínimas requeridas en Silver.
    "open_datetime_utc",
    "open",
    "high",
    "low",
    "close",
    "volume",
]

COLUMNAS_NUMERICAS_PREFERIDAS = [  # Columnas numéricas a resumir si existen.
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "rango_abs",
    "rango_rel_pct",
    "cuerpo_abs",
    "cuerpo_rel_pct",
    "retorno_close_pct",
    "retorno_absoluto_pct",
    "volumen_por_trade",
]

COLUMNAS_CORRELACION_PREFERIDAS = [  # Columnas para matriz de correlación.
    "open",
    "high",
    "low",
    "close",
    "volume",
    "number_of_trades",
    "quote_asset_volume",
    "rango_rel_pct",
    "retorno_close_pct",
]

COLUMNAS_HISTOGRAMA = [  # Columnas para histogramas.
    "close",
    "volume",
    "retorno_close_pct",
    "rango_rel_pct",
]

COLUMNAS_BOXPLOT = [  # Columnas para boxplots.
    "close",
    "volume",
    "retorno_close_pct",
    "rango_rel_pct",
]

COLUMNAS_OUTLIERS = [  # Columnas para detección de outliers IQR.
    "close",
    "volume",
    "retorno_close_pct",
    "rango_rel_pct",
    "number_of_trades",
]


# =========================================================
# FUNCIONES AUXILIARES
# =========================================================
def imprimir_bloque(titulo: str) -> None:  # Imprime separadores legibles en consola.
    print("\n" + "=" * 80)
    print(titulo)
    print("=" * 80)


def asegurar_carpetas() -> None:  # Crea las carpetas necesarias del reporte.
    CARPETA_REPORTES.mkdir(parents=True, exist_ok=True)
    CARPETA_TABLAS.mkdir(parents=True, exist_ok=True)
    CARPETA_FIGURAS.mkdir(parents=True, exist_ok=True)


def a_float(
    valor: Any, default: float = 0.0
) -> float:  # Convierte valores ambiguos a float.
    if valor is None:
        return default
    if isinstance(valor, list):
        if len(valor) == 0:
            return default
        return float(valor[0])
    return float(valor)


def a_int(valor: Any, default: int = 0) -> int:  # Convierte valores ambiguos a int.
    if valor is None:
        return default
    if isinstance(valor, list):
        if len(valor) == 0:
            return default
        return int(valor[0])
    return int(valor)


def obtener_columnas_presentes(
    df: pl.DataFrame,
    columnas_preferidas: list[str],
) -> list[str]:  # Devuelve solo las columnas que existen.
    return [columna for columna in columnas_preferidas if columna in df.columns]


def serie_float_sin_nulos(
    df: pl.DataFrame,
    columna: str,
) -> pl.Series:  # Fuerza una serie float sin nulos para evitar errores de tipado.
    return (
        df.select(pl.col(columna).cast(pl.Float64, strict=False).alias(columna))
        .drop_nulls()
        .get_column(columna)
    )


def cargar_silver() -> pl.DataFrame:  # Lee el archivo Silver.
    if not RUTA_SILVER.exists():
        raise FileNotFoundError(f"No existe el archivo Silver: {RUTA_SILVER}")

    imprimir_bloque("LECTURA DEL ARCHIVO SILVER 1m")
    print(f"Ruta de entrada: {RUTA_SILVER}")

    df = pl.read_parquet(RUTA_SILVER)

    print(f"Filas leídas: {df.height:,}")
    print(f"Columnas leídas: {df.width}")

    return df


def validar_columnas_base(df: pl.DataFrame) -> None:  # Verifica columnas mínimas.
    faltantes = [
        columna for columna in COLUMNAS_BASE_REQUERIDAS if columna not in df.columns
    ]
    if faltantes:
        raise ValueError(
            "Faltan columnas obligatorias en Silver: " + ", ".join(faltantes)
        )


def enriquecer_dataset(df: pl.DataFrame) -> pl.DataFrame:  # Crea variables derivadas.
    df = df.sort("open_datetime_utc")

    if "anio" in df.columns and "año" not in df.columns:
        df = df.rename({"anio": "año"})  # Renombra año con tilde para las tablas.

    df = df.with_columns(
        [
            pl.col("open_datetime_utc").cast(pl.Datetime),
            pl.col("open_datetime_utc").dt.strftime("%Y-%m").alias("periodo_mensual"),
            pl.col("open_datetime_utc").dt.year().alias("año"),
            pl.col("open_datetime_utc").dt.month().alias("mes"),
            (pl.col("high") - pl.col("low")).alias("rango_abs"),
            pl.when(pl.col("open") != 0)
            .then(((pl.col("high") - pl.col("low")) / pl.col("open")) * 100)
            .otherwise(None)
            .alias("rango_rel_pct"),
            (pl.col("close") - pl.col("open")).abs().alias("cuerpo_abs"),
            pl.when(pl.col("open") != 0)
            .then(((pl.col("close") - pl.col("open")).abs() / pl.col("open")) * 100)
            .otherwise(None)
            .alias("cuerpo_rel_pct"),
            pl.when(pl.col("close").shift(1) != 0)
            .then(((pl.col("close") / pl.col("close").shift(1)) - 1) * 100)
            .otherwise(None)
            .alias("retorno_close_pct"),
        ]
    )

    df = df.with_columns(
        pl.col("retorno_close_pct").abs().alias("retorno_absoluto_pct")
    )

    if "number_of_trades" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("number_of_trades") > 0)
            .then(pl.col("volume") / pl.col("number_of_trades"))
            .otherwise(None)
            .alias("volumen_por_trade")
        )

    return df


def calcular_estado_general(df: pl.DataFrame) -> pl.DataFrame:  # Resume estado general.
    diferencia_tiempo = df.select(
        [
            pl.col("open_datetime_utc"),
            pl.col("open_datetime_utc").diff().alias("delta_tiempo"),
        ]
    )

    huecos = diferencia_tiempo.filter(
        pl.col("delta_tiempo").is_not_null()
        & (pl.col("delta_tiempo") != pl.duration(minutes=1))
    )

    duplicados_minuto = (
        df.height - df.unique(subset=["open_datetime_utc"], maintain_order=True).height
    )

    mayor_hueco = (
        huecos.select(pl.col("delta_tiempo").dt.total_seconds().max()).item()
        if huecos.height > 0
        else 0
    )

    return pl.DataFrame(
        {
            "indicador": [
                "filas",
                "columnas",
                "fecha_minima",
                "fecha_maxima",
                "duplicados_open_datetime_utc",
                "huecos_temporales_distintos_1m",
                "mayor_hueco_segundos",
            ],
            "valor": [
                str(df.height),
                str(df.width),
                str(df["open_datetime_utc"].min()),
                str(df["open_datetime_utc"].max()),
                str(duplicados_minuto),
                str(huecos.height),
                str(a_int(mayor_hueco)),
            ],
        }
    )


def calcular_nulos(df: pl.DataFrame) -> pl.DataFrame:  # Cuenta nulos por columna.
    total_filas = df.height
    registros: list[dict[str, Any]] = []

    for columna in df.columns:
        nulos = a_int(df.select(pl.col(columna).null_count()).item())
        porcentaje = (nulos / total_filas) * 100 if total_filas > 0 else 0.0

        registros.append(
            {
                "columna": columna,
                "nulos": nulos,
                "porcentaje_nulos": round(porcentaje, 6),
            }
        )

    return pl.DataFrame(registros).sort(
        ["nulos", "columna"],
        descending=[True, False],
    )


def calcular_descriptivos(
    df: pl.DataFrame,
    columnas: list[str],
) -> pl.DataFrame:  # Calcula descriptivos para columnas numéricas.
    registros: list[dict[str, Any]] = []

    for columna in columnas:
        if columna not in df.columns:
            continue

        serie = serie_float_sin_nulos(df, columna)
        if serie.len() == 0:
            continue

        registros.append(
            {
                "variable": columna,
                "conteo": int(serie.len()),
                "media": a_float(serie.mean()),
                "desviacion_estandar": a_float(serie.std(), default=0.0),
                "minimo": a_float(serie.min()),
                "percentil_1": a_float(serie.quantile(0.01, interpolation="nearest")),
                "percentil_5": a_float(serie.quantile(0.05, interpolation="nearest")),
                "q1": a_float(serie.quantile(0.25, interpolation="nearest")),
                "mediana": a_float(serie.median()),
                "q3": a_float(serie.quantile(0.75, interpolation="nearest")),
                "percentil_95": a_float(serie.quantile(0.95, interpolation="nearest")),
                "percentil_99": a_float(serie.quantile(0.99, interpolation="nearest")),
                "maximo": a_float(serie.max()),
            }
        )

    return pl.DataFrame(registros)


def calcular_metricas_ruido(
    df: pl.DataFrame,
) -> pl.DataFrame:  # Resume métricas de ruido.
    metricas = [
        ("rango_abs", "rango absoluto por vela"),
        ("rango_rel_pct", "rango relativo porcentual por vela"),
        ("cuerpo_abs", "cuerpo absoluto por vela"),
        ("cuerpo_rel_pct", "cuerpo relativo porcentual por vela"),
        ("retorno_close_pct", "retorno porcentual minuto a minuto"),
        ("retorno_absoluto_pct", "retorno absoluto porcentual minuto a minuto"),
    ]

    registros: list[dict[str, Any]] = []

    for columna, descripcion in metricas:
        if columna not in df.columns:
            continue

        serie = serie_float_sin_nulos(df, columna)
        if serie.len() == 0:
            continue

        registros.append(
            {
                "metrica_ruido": columna,
                "descripcion": descripcion,
                "conteo": int(serie.len()),
                "media": a_float(serie.mean()),
                "desviacion_estandar": a_float(serie.std(), default=0.0),
                "mediana": a_float(serie.median()),
                "percentil_95": a_float(serie.quantile(0.95, interpolation="nearest")),
                "percentil_99": a_float(serie.quantile(0.99, interpolation="nearest")),
                "maximo": a_float(serie.max()),
            }
        )

    return pl.DataFrame(registros)


def calcular_outliers_iqr(
    df: pl.DataFrame,
    columnas: list[str],
) -> pl.DataFrame:  # Detecta outliers usando IQR.
    registros: list[dict[str, Any]] = []
    total_filas = df.height

    for columna in columnas:
        if columna not in df.columns:
            continue

        serie = serie_float_sin_nulos(df, columna)
        if serie.len() == 0:
            continue

        q1 = a_float(serie.quantile(0.25, interpolation="nearest"))
        q3 = a_float(serie.quantile(0.75, interpolation="nearest"))
        iqr = q3 - q1
        limite_inferior = q1 - 1.5 * iqr
        limite_superior = q3 + 1.5 * iqr

        conteo_inferiores = a_int((serie < limite_inferior).sum())
        conteo_superiores = a_int((serie > limite_superior).sum())
        conteo_total = conteo_inferiores + conteo_superiores
        porcentaje = (conteo_total / total_filas) * 100 if total_filas > 0 else 0.0

        registros.append(
            {
                "variable": columna,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "limite_inferior": limite_inferior,
                "limite_superior": limite_superior,
                "outliers_inferiores": conteo_inferiores,
                "outliers_superiores": conteo_superiores,
                "outliers_totales": conteo_total,
                "porcentaje_outliers": round(porcentaje, 6),
            }
        )

    return pl.DataFrame(registros).sort("outliers_totales", descending=True)


def calcular_ruido_mensual(df: pl.DataFrame) -> pl.DataFrame:  # Resume ruido por mes.
    tabla = (
        df.group_by("periodo_mensual")
        .agg(
            [
                pl.len().alias("filas_mes"),
                pl.col("close").mean().alias("close_promedio"),
                pl.col("close").min().alias("close_minimo"),
                pl.col("close").max().alias("close_maximo"),
                pl.col("volume").mean().alias("volume_promedio"),
                pl.col("rango_abs").mean().alias("rango_abs_promedio"),
                pl.col("rango_rel_pct").mean().alias("rango_rel_pct_promedio"),
                pl.col("cuerpo_abs").mean().alias("cuerpo_abs_promedio"),
                pl.col("cuerpo_rel_pct").mean().alias("cuerpo_rel_pct_promedio"),
                pl.col("retorno_close_pct").std().alias("retorno_std_pct"),
                pl.col("retorno_absoluto_pct").mean().alias("retorno_abs_promedio_pct"),
                pl.col("retorno_absoluto_pct").max().alias("retorno_abs_max_pct"),
            ]
        )
        .with_columns(
            [
                pl.col("retorno_std_pct").fill_null(0.0),
                (
                    pl.col("rango_rel_pct_promedio") * 0.4
                    + pl.col("retorno_std_pct") * 0.4
                    + pl.col("retorno_abs_promedio_pct") * 0.2
                ).alias("indice_ruido_mensual"),
            ]
        )
        .sort("periodo_mensual")
    )

    return tabla


def calcular_close_promedio_periodos(
    df: pl.DataFrame,
) -> pl.DataFrame:  # Close promedio mensual.
    return (
        df.group_by("periodo_mensual")
        .agg(
            [
                pl.len().alias("filas_mes"),
                pl.col("close").mean().alias("close_promedio"),
                pl.col("close").min().alias("close_minimo"),
                pl.col("close").max().alias("close_maximo"),
                pl.col("open_datetime_utc").min().alias("fecha_inicio_mes"),
                pl.col("open_datetime_utc").max().alias("fecha_fin_mes"),
            ]
        )
        .sort("close_promedio")
    )


def calcular_eventos_extremos_mensuales(
    df: pl.DataFrame,
) -> tuple[float, pl.DataFrame]:  # Resume eventos extremos por mes.
    umbral_extremo = a_float(
        df.select(
            pl.col("retorno_absoluto_pct")
            .cast(pl.Float64, strict=False)
            .quantile(CUANTIL_EVENTO_EXTREMO, interpolation="nearest")
            .alias("valor")
        ).item()
    )

    tabla = (
        df.group_by("periodo_mensual")
        .agg(
            [
                pl.len().alias("filas_mes"),
                (
                    (pl.col("retorno_absoluto_pct") >= umbral_extremo)
                    .cast(pl.Int64)
                    .sum()
                ).alias("eventos_extremos"),
                pl.col("retorno_absoluto_pct").max().alias("retorno_extremo_max_pct"),
                pl.col("retorno_close_pct").min().alias("retorno_min_pct"),
                pl.col("retorno_close_pct").max().alias("retorno_max_pct"),
            ]
        )
        .with_columns(
            ((pl.col("eventos_extremos") / pl.col("filas_mes")) * 100).alias(
                "porcentaje_eventos_extremos"
            )
        )
        .sort("periodo_mensual")
    )

    return umbral_extremo, tabla


def calcular_correlacion_larga(
    df: pl.DataFrame,
    columnas: list[str],
) -> tuple[pl.DataFrame, list[str], np.ndarray]:  # Calcula correlación larga y matriz.
    registros: list[dict[str, Any]] = []
    n = len(columnas)
    matriz = np.zeros((n, n), dtype=float)

    for i, col_x in enumerate(columnas):
        for j, col_y in enumerate(columnas):
            valor_crudo = df.select(pl.corr(col_x, col_y).alias("valor")).item()
            valor_float = np.nan if valor_crudo is None else float(valor_crudo)
            matriz[i, j] = valor_float

            registros.append(
                {
                    "variable_x": col_x,
                    "variable_y": col_y,
                    "correlacion": valor_float,
                }
            )

    return pl.DataFrame(registros), columnas, matriz


def muestrear_dataframe(
    df: pl.DataFrame,
    max_puntos: int,
) -> pl.DataFrame:  # Reduce el número de filas para gráficos.
    if df.height <= max_puntos:
        return df

    salto = ceil(df.height / max_puntos)

    return (
        df.with_row_index("indice_muestreo")
        .filter((pl.col("indice_muestreo") % salto) == 0)
        .drop("indice_muestreo")
    )


def construir_tabla_histogramas(
    df: pl.DataFrame,
    columnas: list[str],
    bins: int,
) -> pl.DataFrame:  # Exporta histogramas en formato largo.
    registros: list[dict[str, Any]] = []

    for columna in columnas:
        if columna not in df.columns:
            continue

        valores = serie_float_sin_nulos(df, columna).to_numpy()
        if valores.size == 0:
            continue

        frecuencias, bordes = np.histogram(valores, bins=bins)

        for indice in range(len(frecuencias)):
            registros.append(
                {
                    "variable": columna,
                    "bin_indice": indice + 1,
                    "bin_inicio": float(bordes[indice]),
                    "bin_fin": float(bordes[indice + 1]),
                    "frecuencia": int(frecuencias[indice]),
                }
            )

    return pl.DataFrame(registros)


def construir_tabla_boxplot(
    df: pl.DataFrame,
    columnas: list[str],
) -> pl.DataFrame:  # Resume estadísticos de boxplot.
    registros: list[dict[str, Any]] = []

    for columna in columnas:
        if columna not in df.columns:
            continue

        serie = serie_float_sin_nulos(df, columna)
        if serie.len() == 0:
            continue

        q1 = a_float(serie.quantile(0.25, interpolation="nearest"))
        mediana = a_float(serie.median())
        q3 = a_float(serie.quantile(0.75, interpolation="nearest"))
        iqr = q3 - q1
        limite_inferior = q1 - 1.5 * iqr
        limite_superior = q3 + 1.5 * iqr
        bigote_inferior = a_float(
            serie.filter(serie >= limite_inferior).min(), default=q1
        )
        bigote_superior = a_float(
            serie.filter(serie <= limite_superior).max(), default=q3
        )
        outliers = a_int(((serie < limite_inferior) | (serie > limite_superior)).sum())

        registros.append(
            {
                "variable": columna,
                "minimo": a_float(serie.min()),
                "q1": q1,
                "mediana": mediana,
                "q3": q3,
                "maximo": a_float(serie.max()),
                "iqr": iqr,
                "bigote_inferior": bigote_inferior,
                "bigote_superior": bigote_superior,
                "outliers": outliers,
            }
        )

    return pl.DataFrame(registros)


def guardar_tabla_csv(df: pl.DataFrame, ruta: Path) -> None:  # Guarda una tabla CSV.
    df.write_csv(ruta)
    print(f"Tabla guardada: {ruta}")


def guardar_figura_histogramas(
    df: pl.DataFrame,
    columnas: list[str],
    ruta: Path,
) -> None:  # Crea figura de histogramas.
    columnas_presentes = [columna for columna in columnas if columna in df.columns]
    if not columnas_presentes:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes_planos = axes.ravel()

    for indice, columna in enumerate(columnas_presentes[:4]):
        valores = serie_float_sin_nulos(df, columna).to_numpy()
        if valores.size == 0:
            continue

        axes_planos[indice].hist(valores, bins=BINS_HISTOGRAMA)
        axes_planos[indice].set_title(f"Histograma de {columna}")
        axes_planos[indice].set_xlabel(columna)
        axes_planos[indice].set_ylabel("frecuencia")

    for indice in range(len(columnas_presentes[:4]), 4):
        axes_planos[indice].axis("off")

    fig.tight_layout()
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura guardada: {ruta}")


def guardar_figura_boxplots(
    df: pl.DataFrame,
    columnas: list[str],
    ruta: Path,
) -> None:  # Crea figura de boxplots.
    columnas_presentes = [columna for columna in columnas if columna in df.columns]
    datos: list[np.ndarray] = []
    etiquetas: list[str] = []

    for columna in columnas_presentes:
        serie_muestreada = muestrear_dataframe(
            df.select(
                pl.col(columna).cast(pl.Float64, strict=False).alias(columna)
            ).drop_nulls(),
            MAX_PUNTOS_BOXPLOT,
        )
        valores = serie_muestreada.get_column(columna).to_numpy()
        if valores.size == 0:
            continue

        datos.append(valores)
        etiquetas.append(columna)

    if not datos:
        return

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.boxplot(datos, patch_artist=False, showfliers=True)
    ax.set_xticks(np.arange(1, len(etiquetas) + 1))
    ax.set_xticklabels(etiquetas, rotation=20)
    ax.set_title("Boxplots de variables principales - Silver 1m")
    ax.set_ylabel("valor")

    fig.tight_layout()
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura guardada: {ruta}")


def guardar_figura_series_temporales(
    tabla_series: pl.DataFrame,
    ruta: Path,
) -> None:  # Crea figura temporal de close.
    if tabla_series.height == 0:
        return

    fechas = tabla_series.get_column("open_datetime_utc").to_list()

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(fechas, tabla_series.get_column("close").to_list())
    ax.set_title("Serie temporal muestreada de close - Silver 1m")
    ax.set_xlabel("fecha")
    ax.set_ylabel("close")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")

    fig.tight_layout()
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura guardada: {ruta}")


def guardar_figura_volumen(
    tabla_series: pl.DataFrame,
    ruta: Path,
) -> None:  # Crea figura temporal de volume.
    if tabla_series.height == 0 or "volume" not in tabla_series.columns:
        return

    fechas = tabla_series.get_column("open_datetime_utc").to_list()

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(fechas, tabla_series.get_column("volume").to_list())
    ax.set_title("Serie temporal muestreada de volume - Silver 1m")
    ax.set_xlabel("fecha")
    ax.set_ylabel("volume")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")

    fig.tight_layout()
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura guardada: {ruta}")


def guardar_figura_correlacion(
    columnas: list[str],
    matriz: np.ndarray,
    ruta: Path,
) -> None:  # Crea mapa de calor de correlación.
    if len(columnas) == 0:
        return

    fig, ax = plt.subplots(figsize=(10, 8))
    imagen = ax.imshow(matriz)
    ax.set_title("Matriz de correlación - Silver 1m")
    ax.set_xticks(range(len(columnas)))
    ax.set_yticks(range(len(columnas)))
    ax.set_xticklabels(columnas, rotation=45, ha="right")
    ax.set_yticklabels(columnas)

    for fila in range(len(columnas)):
        for columna in range(len(columnas)):
            valor = matriz[fila, columna]
            texto = f"{valor:.2f}" if not np.isnan(valor) else "nan"
            ax.text(columna, fila, texto, ha="center", va="center", fontsize=8)

    fig.colorbar(imagen, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura guardada: {ruta}")


def guardar_figura_ruido_mensual(
    tabla_ruido: pl.DataFrame,
    ruta: Path,
) -> None:  # Crea figura de ruido mensual.
    if tabla_ruido.height == 0:
        return

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(
        tabla_ruido.get_column("periodo_mensual").to_list(),
        tabla_ruido.get_column("indice_ruido_mensual").to_list(),
    )
    ax.set_title("Índice de ruido mensual - Silver 1m")
    ax.set_xlabel("periodo_mensual")
    ax.set_ylabel("indice_ruido_mensual")
    ax.tick_params(axis="x", rotation=90)

    fig.tight_layout()
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura guardada: {ruta}")


def guardar_figura_eventos_extremos(
    tabla_eventos: pl.DataFrame,
    ruta: Path,
) -> None:  # Crea figura de eventos extremos mensuales.
    if tabla_eventos.height == 0:
        return

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(
        tabla_eventos.get_column("periodo_mensual").to_list(),
        tabla_eventos.get_column("eventos_extremos").to_list(),
    )
    ax.set_title("Eventos extremos mensuales - Silver 1m")
    ax.set_xlabel("periodo_mensual")
    ax.set_ylabel("eventos_extremos")
    ax.tick_params(axis="x", rotation=90)

    fig.tight_layout()
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura guardada: {ruta}")


def guardar_figuras_dispersion(
    df: pl.DataFrame,
) -> None:  # Crea dispersiones y sus tablas.
    pares = [
        ("close", "volume", "dispersion_close_vs_volume_silver_1m.png"),
        (
            "close",
            "number_of_trades",
            "dispersion_close_vs_number_of_trades_silver_1m.png",
        ),
        (
            "retorno_close_pct",
            "volume",
            "dispersion_retorno_close_pct_vs_volume_silver_1m.png",
        ),
    ]

    for eje_x, eje_y, nombre in pares:
        if eje_x not in df.columns or eje_y not in df.columns:
            continue

        tabla = muestrear_dataframe(
            df.select(["open_datetime_utc", eje_x, eje_y]).drop_nulls(),
            MAX_PUNTOS_SCATTER,
        )

        if tabla.height == 0:
            continue

        fig, ax = plt.subplots(figsize=(9, 7))
        ax.scatter(
            tabla.get_column(eje_x).to_numpy(),
            tabla.get_column(eje_y).to_numpy(),
            s=8,
            alpha=0.5,
        )
        ax.set_title(f"Dispersión {eje_x} vs {eje_y} - Silver 1m")
        ax.set_xlabel(eje_x)
        ax.set_ylabel(eje_y)

        fig.tight_layout()
        ruta_figura = CARPETA_FIGURAS / nombre
        fig.savefig(ruta_figura, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Figura guardada: {ruta_figura}")

        ruta_tabla = CARPETA_TABLAS / nombre.replace(
            "dispersion_", "tabla_dispersion_"
        ).replace(".png", ".csv")
        guardar_tabla_csv(tabla, ruta_tabla)


def construir_resumen_narrativo(
    estado_general: pl.DataFrame,
    tabla_nulos: pl.DataFrame,
    tabla_ruido_mensual: pl.DataFrame,
    top_bajos: pl.DataFrame,
    top_altos: pl.DataFrame,
    tabla_outliers: pl.DataFrame,
    umbral_evento_extremo: float,
    tabla_eventos_extremos: pl.DataFrame,
) -> str:  # Construye el resumen narrativo final.
    indicador_a_valor = dict(
        zip(
            estado_general.get_column("indicador").to_list(),
            estado_general.get_column("valor").to_list(),
        )
    )

    columna_mas_nulos = (
        tabla_nulos.row(0, named=True) if tabla_nulos.height > 0 else None
    )
    mes_mas_ruidoso = (
        tabla_ruido_mensual.sort("indice_ruido_mensual", descending=True).row(
            0, named=True
        )
        if tabla_ruido_mensual.height > 0
        else None
    )
    mes_mas_estable = (
        tabla_ruido_mensual.sort("indice_ruido_mensual").row(0, named=True)
        if tabla_ruido_mensual.height > 0
        else None
    )
    periodo_mas_bajo = top_bajos.row(0, named=True) if top_bajos.height > 0 else None
    periodo_mas_alto = top_altos.row(0, named=True) if top_altos.height > 0 else None
    variable_mas_outliers = (
        tabla_outliers.row(0, named=True) if tabla_outliers.height > 0 else None
    )
    mes_mas_extremos = (
        tabla_eventos_extremos.sort("eventos_extremos", descending=True).row(
            0, named=True
        )
        if tabla_eventos_extremos.height > 0
        else None
    )

    lineas: list[str] = []
    lineas.append("RESUMEN NARRATIVO DEL ANALISIS EXPLORATORIO SILVER BTCUSDT 1m")
    lineas.append("=" * 80)
    lineas.append(f"Fecha de ejecución: {datetime.now().isoformat(timespec='seconds')}")
    lineas.append("")
    lineas.append("1. Estado general del dataset")
    lineas.append(
        f"El archivo Silver contiene {indicador_a_valor.get('filas', '0')} filas y {indicador_a_valor.get('columnas', '0')} columnas."
    )
    lineas.append(
        f"La cobertura temporal analizada va desde {indicador_a_valor.get('fecha_minima', 'N/D')} hasta {indicador_a_valor.get('fecha_maxima', 'N/D')}."
    )
    lineas.append(
        f"Se observaron {indicador_a_valor.get('duplicados_open_datetime_utc', '0')} duplicados por minuto y {indicador_a_valor.get('huecos_temporales_distintos_1m', '0')} huecos temporales distintos de un minuto."
    )
    lineas.append("")
    lineas.append("2. Nulos")
    if columna_mas_nulos is not None:
        lineas.append(
            f"La columna con más nulos es {columna_mas_nulos['columna']}, con {columna_mas_nulos['nulos']} registros nulos ({columna_mas_nulos['porcentaje_nulos']:.6f}%)."
        )
    else:
        lineas.append("No se detectaron nulos relevantes en las columnas analizadas.")
    lineas.append("")
    lineas.append("3. Ruido y estabilidad")
    if mes_mas_ruidoso is not None:
        lineas.append(
            f"El mes más ruidoso, según el índice compuesto de ruido, es {mes_mas_ruidoso['periodo_mensual']} con un índice de {mes_mas_ruidoso['indice_ruido_mensual']:.6f}."
        )
    if mes_mas_estable is not None:
        lineas.append(
            f"El mes más estable es {mes_mas_estable['periodo_mensual']} con un índice de {mes_mas_estable['indice_ruido_mensual']:.6f}."
        )
    lineas.append("")
    lineas.append("4. Periodos con close promedio")
    if periodo_mas_bajo is not None:
        lineas.append(
            f"El periodo mensual con close promedio más bajo es {periodo_mas_bajo['periodo_mensual']} con un promedio de {a_float(periodo_mas_bajo['close_promedio']):.6f}."
        )
    if periodo_mas_alto is not None:
        lineas.append(
            f"El periodo mensual con close promedio más alto es {periodo_mas_alto['periodo_mensual']} con un promedio de {a_float(periodo_mas_alto['close_promedio']):.6f}."
        )
    lineas.append("")
    lineas.append("5. Outliers")
    if variable_mas_outliers is not None:
        lineas.append(
            f"La variable con mayor número de outliers por criterio IQR es {variable_mas_outliers['variable']} con {variable_mas_outliers['outliers_totales']} observaciones extremas ({a_float(variable_mas_outliers['porcentaje_outliers']):.6f}%)."
        )
    lineas.append("")
    lineas.append("6. Eventos extremos")
    lineas.append(
        f"El umbral global de evento extremo se definió con el percentil {CUANTIL_EVENTO_EXTREMO:.3f} del retorno absoluto, equivalente a {umbral_evento_extremo:.6f}%."
    )
    if mes_mas_extremos is not None:
        lineas.append(
            f"El mes con más eventos extremos es {mes_mas_extremos['periodo_mensual']} con {mes_mas_extremos['eventos_extremos']} eventos."
        )
    lineas.append("")
    lineas.append("7. Salidas generadas")
    lineas.append(f"Tablas CSV: {CARPETA_TABLAS}")
    lineas.append(f"Figuras PNG: {CARPETA_FIGURAS}")
    lineas.append(f"Resumen TXT: {RUTA_RESUMEN}")
    lineas.append("=" * 80)

    return "\n".join(lineas)


# =========================================================
# FUNCION PRINCIPAL
# =========================================================
def main() -> None:  # Controla todo el análisis Silver.
    asegurar_carpetas()
    df = cargar_silver()
    validar_columnas_base(df)
    df = enriquecer_dataset(df)

    imprimir_bloque("ANALISIS DEL ESTADO GENERAL")
    estado_general = calcular_estado_general(df)
    print(estado_general)
    guardar_tabla_csv(
        estado_general,
        CARPETA_TABLAS / "tabla_estado_general_silver_1m.csv",
    )

    imprimir_bloque("ANALISIS DE NULOS")
    tabla_nulos = calcular_nulos(df)
    print(tabla_nulos)
    guardar_tabla_csv(
        tabla_nulos,
        CARPETA_TABLAS / "tabla_nulos_silver_1m.csv",
    )

    columnas_numericas = obtener_columnas_presentes(df, COLUMNAS_NUMERICAS_PREFERIDAS)

    imprimir_bloque("DESCRIPTIVOS GENERALES")
    tabla_descriptivos = calcular_descriptivos(df, columnas_numericas)
    print(tabla_descriptivos)
    guardar_tabla_csv(
        tabla_descriptivos,
        CARPETA_TABLAS / "tabla_descriptivos_silver_1m.csv",
    )

    imprimir_bloque("METRICAS DE RUIDO")
    tabla_metricas_ruido = calcular_metricas_ruido(df)
    print(tabla_metricas_ruido)
    guardar_tabla_csv(
        tabla_metricas_ruido,
        CARPETA_TABLAS / "tabla_metricas_ruido_silver_1m.csv",
    )

    imprimir_bloque("OUTLIERS POR IQR")
    tabla_outliers = calcular_outliers_iqr(df, COLUMNAS_OUTLIERS)
    print(tabla_outliers)
    guardar_tabla_csv(
        tabla_outliers,
        CARPETA_TABLAS / "tabla_outliers_silver_1m.csv",
    )

    imprimir_bloque("RUIDO MENSUAL")
    tabla_ruido_mensual = calcular_ruido_mensual(df)
    print(tabla_ruido_mensual)
    guardar_tabla_csv(
        tabla_ruido_mensual,
        CARPETA_TABLAS / "tabla_ruido_mensual_silver_1m.csv",
    )

    tabla_top_10_meses_mas_ruidosos = tabla_ruido_mensual.sort(
        "indice_ruido_mensual", descending=True
    ).head(10)
    tabla_top_10_meses_mas_estables = tabla_ruido_mensual.sort(
        "indice_ruido_mensual"
    ).head(10)

    guardar_tabla_csv(
        tabla_top_10_meses_mas_ruidosos,
        CARPETA_TABLAS / "tabla_top_10_meses_mas_ruidosos_silver_1m.csv",
    )
    guardar_tabla_csv(
        tabla_top_10_meses_mas_estables,
        CARPETA_TABLAS / "tabla_top_10_meses_mas_estables_silver_1m.csv",
    )

    imprimir_bloque("PERIODOS CON CLOSE PROMEDIO MAS BAJO Y MAS ALTO")
    tabla_close_promedio_periodos = calcular_close_promedio_periodos(df)
    tabla_top_10_bajos = tabla_close_promedio_periodos.head(10)
    tabla_top_10_altos = tabla_close_promedio_periodos.sort(
        "close_promedio", descending=True
    ).head(10)
    print(tabla_top_10_bajos)
    print(tabla_top_10_altos)

    guardar_tabla_csv(
        tabla_top_10_bajos,
        CARPETA_TABLAS / "tabla_top_10_periodos_close_mas_bajos_silver_1m.csv",
    )
    guardar_tabla_csv(
        tabla_top_10_altos,
        CARPETA_TABLAS / "tabla_top_10_periodos_close_mas_altos_silver_1m.csv",
    )

    imprimir_bloque("EVENTOS EXTREMOS MENSUALES")
    umbral_evento_extremo, tabla_eventos_extremos = calcular_eventos_extremos_mensuales(
        df
    )
    print(f"Umbral global de evento extremo (%): {umbral_evento_extremo:.6f}")
    print(tabla_eventos_extremos)
    guardar_tabla_csv(
        tabla_eventos_extremos,
        CARPETA_TABLAS / "tabla_eventos_extremos_mensuales_silver_1m.csv",
    )

    imprimir_bloque("MATRIZ DE CORRELACION")
    columnas_correlacion = obtener_columnas_presentes(
        df, COLUMNAS_CORRELACION_PREFERIDAS
    )
    tabla_correlacion_larga, etiquetas_correlacion, matriz_correlacion = (
        calcular_correlacion_larga(df, columnas_correlacion)
    )
    print(tabla_correlacion_larga)
    guardar_tabla_csv(
        tabla_correlacion_larga,
        CARPETA_TABLAS / "tabla_correlacion_larga_silver_1m.csv",
    )

    imprimir_bloque("TABLAS PARA HISTOGRAMAS, BOXPLOTS Y SERIES MUESTREADAS")
    tabla_histogramas = construir_tabla_histogramas(
        df,
        COLUMNAS_HISTOGRAMA,
        BINS_HISTOGRAMA,
    )
    guardar_tabla_csv(
        tabla_histogramas,
        CARPETA_TABLAS / "tabla_histogramas_silver_1m.csv",
    )

    tabla_boxplot = construir_tabla_boxplot(df, COLUMNAS_BOXPLOT)
    guardar_tabla_csv(
        tabla_boxplot,
        CARPETA_TABLAS / "tabla_boxplot_silver_1m.csv",
    )

    columnas_series = [
        columna
        for columna in [
            "open_datetime_utc",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "retorno_close_pct",
            "rango_rel_pct",
            "number_of_trades",
        ]
        if columna in df.columns
    ]
    tabla_series_muestreadas = muestrear_dataframe(
        df.select(columnas_series),
        MAX_PUNTOS_SERIES,
    )
    guardar_tabla_csv(
        tabla_series_muestreadas,
        CARPETA_TABLAS / "tabla_series_muestreadas_silver_1m.csv",
    )

    imprimir_bloque("GENERACION DE FIGURAS PNG")
    guardar_figura_histogramas(
        df,
        COLUMNAS_HISTOGRAMA,
        CARPETA_FIGURAS / "histogramas_silver_1m.png",
    )
    guardar_figura_boxplots(
        df,
        COLUMNAS_BOXPLOT,
        CARPETA_FIGURAS / "boxplots_silver_1m.png",
    )
    guardar_figura_series_temporales(
        tabla_series_muestreadas,
        CARPETA_FIGURAS / "serie_close_muestreada_silver_1m.png",
    )
    guardar_figura_volumen(
        tabla_series_muestreadas,
        CARPETA_FIGURAS / "serie_volume_muestreada_silver_1m.png",
    )
    guardar_figura_correlacion(
        etiquetas_correlacion,
        matriz_correlacion,
        CARPETA_FIGURAS / "matriz_correlacion_silver_1m.png",
    )
    guardar_figura_ruido_mensual(
        tabla_ruido_mensual,
        CARPETA_FIGURAS / "ruido_mensual_silver_1m.png",
    )
    guardar_figura_eventos_extremos(
        tabla_eventos_extremos,
        CARPETA_FIGURAS / "eventos_extremos_mensuales_silver_1m.png",
    )
    guardar_figuras_dispersion(df)

    imprimir_bloque("RESUMEN NARRATIVO")
    resumen_narrativo = construir_resumen_narrativo(
        estado_general=estado_general,
        tabla_nulos=tabla_nulos,
        tabla_ruido_mensual=tabla_ruido_mensual,
        top_bajos=tabla_top_10_bajos,
        top_altos=tabla_top_10_altos,
        tabla_outliers=tabla_outliers,
        umbral_evento_extremo=umbral_evento_extremo,
        tabla_eventos_extremos=tabla_eventos_extremos,
    )
    RUTA_RESUMEN.write_text(resumen_narrativo, encoding="utf-8")
    print(resumen_narrativo)

    imprimir_bloque("PROCESO TERMINADO")
    print(f"Tablas CSV generadas en: {CARPETA_TABLAS}")
    print(f"Figuras PNG generadas en: {CARPETA_FIGURAS}")
    print(f"Resumen TXT generado en: {RUTA_RESUMEN}")


if __name__ == "__main__":  # Ejecuta el script directamente.
    main()
