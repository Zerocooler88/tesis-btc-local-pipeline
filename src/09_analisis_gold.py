from __future__ import annotations  # Permite usar anotaciones modernas de tipos.

from pathlib import Path  # Maneja rutas y carpetas del proyecto.
from datetime import datetime  # Registra fecha y hora en el resumen.
import argparse  # Permite pasar argumentos desde PowerShell.
import math  # Ayuda en cálculos de muestreo y escalado.

import matplotlib  # Configura backend de gráficos para guardar PNG sin interfaz.

matplotlib.use("Agg")  # Usa backend no interactivo para entornos sin ventana gráfica.
import matplotlib.pyplot as plt  # Genera figuras PNG para tesis.
from matplotlib.figure import Figure  # Importa correctamente la clase Figure.
import numpy as np  # Realiza histogramas, cuantiles, correlaciones y métricas numéricas.
import polars as pl  # Lee Parquet, transforma tablas y exporta CSV.


# =========================================================
# CONFIGURACION GENERAL
# =========================================================
SIMBOLO = "BTCUSDT"  # Símbolo del mercado analizado.
FRECUENCIA = "1h"  # Frecuencia analítica final de la capa Gold.

CARPETA_GOLD = Path("data/gold/spot/BTCUSDT/1h")  # Carpeta esperada del dataset Gold.
RUTA_GOLD_PREFERIDA = (
    CARPETA_GOLD / "btcusdt_spot_1h_gold_2019_2026.parquet"
)  # Archivo Gold preferido si existe con este nombre.

CARPETA_REPORTE = Path(
    "reports/analisis_gold_1h"
)  # Carpeta principal del análisis Gold.
CARPETA_TABLAS = (
    CARPETA_REPORTE / "tablas"
)  # Carpeta para tablas CSV compatibles con Tableau.
CARPETA_FIGURAS = CARPETA_REPORTE / "figuras"  # Carpeta para figuras PNG de la tesis.
RUTA_RESUMEN = CARPETA_REPORTE / "resumen_analisis.txt"  # Resumen narrativo final.

INTERVALO_ESPERADO_HORAS = 1  # Entre una fila Gold y la siguiente debe existir 1 hora.

COLUMNAS_CORE = [  # Columnas mínimas que idealmente no deben tener nulos.
    "open_datetime_utc",
    "open",
    "high",
    "low",
    "close",
    "volume",
]

COLUMNAS_NUMERICAS_PRIORIZADAS = (
    [  # Variables numéricas más relevantes para EDA y Tableau.
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_asset_volume",
        "number_of_trades",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
        "rango_hl",
        "cuerpo_oc",
        "return_1h",
        "log_return_1h",
        "volatilidad_24h",
        "sma_24h",
        "sma_168h",
        "volumen_sma_24h",
    ]
)

TIPOS_NUMERICOS = {  # Tipos Polars considerados numéricos.
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
    pl.Float32,
    pl.Float64,
}


# =========================================================
# ARGUMENTOS DE EJECUCION
# =========================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analisis exploratorio exclusivo de la capa Gold 1h."
    )
    parser.add_argument(
        "--archivo-gold",
        type=str,
        default="",
        help="Ruta exacta del archivo Gold Parquet. Si no se indica, el script intenta detectarlo.",
    )
    parser.add_argument(
        "--max-puntos-figura",
        type=int,
        default=2000,
        help="Cantidad maxima de puntos para las figuras de series temporales y dispersion.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=30,
        help="Cantidad de bins para histogramas.",
    )
    parser.add_argument(
        "--top-extremos",
        type=int,
        default=20,
        help="Cantidad de eventos extremos a exportar y graficar.",
    )
    return parser.parse_args()


# =========================================================
# UTILIDADES GENERALES
# =========================================================
def imprimir_bloque(titulo: str) -> None:
    print("=" * 78)
    print(titulo)
    print("=" * 78)


def asegurar_carpetas() -> None:
    CARPETA_REPORTE.mkdir(parents=True, exist_ok=True)  # Crea carpeta principal.
    CARPETA_TABLAS.mkdir(parents=True, exist_ok=True)  # Crea carpeta de tablas.
    CARPETA_FIGURAS.mkdir(parents=True, exist_ok=True)  # Crea carpeta de figuras.


def resolver_ruta_gold(ruta_argumento: str) -> Path:
    if ruta_argumento:
        ruta = Path(ruta_argumento)
        if not ruta.exists():
            raise FileNotFoundError(
                f"No existe el archivo indicado en --archivo-gold: {ruta}"
            )
        return ruta

    if RUTA_GOLD_PREFERIDA.exists():
        return RUTA_GOLD_PREFERIDA

    candidatos = sorted(CARPETA_GOLD.glob("*gold*.parquet"))
    if not candidatos:
        candidatos = sorted(CARPETA_GOLD.glob("*.parquet"))

    if not candidatos:
        raise FileNotFoundError(
            "No se encontro ningun archivo Gold Parquet en data/gold/spot/BTCUSDT/1h"
        )

    return candidatos[0]


def leer_gold(ruta_gold: Path) -> pl.DataFrame:
    imprimir_bloque("INICIO DEL ANALISIS EXPLORATORIO DE LA CAPA GOLD 1H")
    print(f"Leyendo Gold desde: {ruta_gold}")

    df = pl.read_parquet(ruta_gold)  # Lee el parquet Gold.

    if "open_datetime_utc" not in df.columns:
        raise ValueError(
            "El archivo Gold no contiene la columna obligatoria 'open_datetime_utc'."
        )

    dtype_tiempo = df.schema["open_datetime_utc"]  # Revisa tipo temporal de la columna.
    if dtype_tiempo == pl.Utf8:
        df = df.with_columns(
            pl.col("open_datetime_utc")
            .str.to_datetime(strict=False)
            .alias("open_datetime_utc")
        )
    elif dtype_tiempo == pl.Date:
        df = df.with_columns(
            pl.col("open_datetime_utc").cast(pl.Datetime).alias("open_datetime_utc")
        )

    df = df.sort("open_datetime_utc")  # Ordena cronológicamente.

    print(f"Filas Gold: {df.height:,}")
    print(f"Columnas Gold: {df.width}")
    return df


def enriquecer_gold(df: pl.DataFrame) -> pl.DataFrame:
    df = df.sort("open_datetime_utc")  # Ordena por seguridad.

    if "anio" in df.columns and "año" not in df.columns:
        df = df.rename({"anio": "año"})  # Renombra año con tilde para las tablas.

    columnas_a_crear = []

    if "rango_hl" not in df.columns and {"high", "low"}.issubset(set(df.columns)):
        columnas_a_crear.append(
            (pl.col("high") - pl.col("low")).alias("rango_hl")
        )  # Crea rango high-low.

    if "cuerpo_oc" not in df.columns and {"close", "open"}.issubset(set(df.columns)):
        columnas_a_crear.append(
            (pl.col("close") - pl.col("open")).alias("cuerpo_oc")
        )  # Crea diferencia close-open.

    if "return_1h" not in df.columns and "close" in df.columns:
        columnas_a_crear.append(
            ((pl.col("close") / pl.col("close").shift(1)) - 1).alias("return_1h")
        )  # Crea retorno simple.

    if "log_return_1h" not in df.columns and "close" in df.columns:
        columnas_a_crear.append(
            (pl.col("close") / pl.col("close").shift(1)).log().alias("log_return_1h")
        )  # Crea retorno logarítmico.

    if columnas_a_crear:
        df = df.with_columns(columnas_a_crear)

    columnas_rolling = []

    if "sma_24h" not in df.columns and "close" in df.columns:
        columnas_rolling.append(
            pl.col("close").rolling_mean(window_size=24).alias("sma_24h")
        )  # Media móvil de 24 horas.

    if "sma_168h" not in df.columns and "close" in df.columns:
        columnas_rolling.append(
            pl.col("close").rolling_mean(window_size=168).alias("sma_168h")
        )  # Media móvil de 168 horas.

    if "volatilidad_24h" not in df.columns and "log_return_1h" in df.columns:
        columnas_rolling.append(
            pl.col("log_return_1h").rolling_std(window_size=24).alias("volatilidad_24h")
        )  # Volatilidad rolling 24h.

    if "volumen_sma_24h" not in df.columns and "volume" in df.columns:
        columnas_rolling.append(
            pl.col("volume").rolling_mean(window_size=24).alias("volumen_sma_24h")
        )  # Media móvil de volumen 24h.

    if columnas_rolling:
        df = df.with_columns(columnas_rolling)

    columnas_calendario = []

    if "año" not in df.columns:
        columnas_calendario.append(
            pl.col("open_datetime_utc").dt.year().alias("año")
        )  # Año.

    if "mes" not in df.columns:
        columnas_calendario.append(
            pl.col("open_datetime_utc").dt.month().alias("mes")
        )  # Mes.

    if "dia" not in df.columns:
        columnas_calendario.append(
            pl.col("open_datetime_utc").dt.day().alias("dia")
        )  # Día.

    if "hora" not in df.columns:
        columnas_calendario.append(
            pl.col("open_datetime_utc").dt.hour().alias("hora")
        )  # Hora.

    if "periodo_mes" not in df.columns:
        columnas_calendario.append(
            pl.col("open_datetime_utc").dt.strftime("%Y-%m").alias("periodo_mes")
        )  # Periodo mensual YYYY-MM.

    if columnas_calendario:
        df = df.with_columns(columnas_calendario)

    return df


def es_numerica(dtype: pl.DataType) -> bool:
    return dtype in TIPOS_NUMERICOS


def seleccionar_columnas_numericas(df: pl.DataFrame) -> list[str]:
    columnas = [
        columna
        for columna in COLUMNAS_NUMERICAS_PRIORIZADAS
        if columna in df.columns and es_numerica(df.schema[columna])
    ]

    columnas = list(dict.fromkeys(columnas))  # Elimina duplicados por seguridad.

    if columnas:
        return columnas

    return [
        columna
        for columna, dtype in df.schema.items()
        if es_numerica(dtype) and columna not in {"año", "mes", "dia", "hora"}
    ]


def guardar_csv(df: pl.DataFrame, nombre_archivo: str) -> Path:
    ruta = CARPETA_TABLAS / nombre_archivo  # Define la ruta final del CSV.
    df.write_csv(ruta)  # Exporta la tabla.
    return ruta


def guardar_figura(fig: Figure, nombre_archivo: str) -> Path:
    ruta = CARPETA_FIGURAS / nombre_archivo  # Define la ruta final del PNG.
    fig.savefig(
        ruta, dpi=200, bbox_inches="tight"
    )  # Guarda la figura en alta resolución.
    plt.close(fig)  # Cierra la figura para liberar memoria.
    return ruta


# =========================================================
# TABLAS DE ANALISIS
# =========================================================
def construir_tabla_estado_dataset(
    df: pl.DataFrame,
    ruta_gold: Path,
    continuidad_resumen: pl.DataFrame,
    nulos_core_total: int,
) -> pl.DataFrame:
    fecha_min = df["open_datetime_utc"].min()  # Fecha mínima del Gold.
    fecha_max = df["open_datetime_utc"].max()  # Fecha máxima del Gold.
    timestamps_duplicados = int(
        df.height - df.unique(subset=["open_datetime_utc"]).height
    )  # Cuenta timestamps duplicados.

    resumen_cont = continuidad_resumen.row(0, named=True)  # Resumen de continuidad.

    return pl.DataFrame(
        [
            {
                "dataset": "gold_btcusdt_1h",
                "ruta_archivo": str(ruta_gold),
                "archivo": ruta_gold.name,
                "filas": int(df.height),
                "columnas": int(df.width),
                "fecha_minima": str(fecha_min),
                "fecha_maxima": str(fecha_max),
                "timestamps_duplicados": timestamps_duplicados,
                "nulos_columnas_core": int(nulos_core_total),
                "intervalos_esperados_horas": INTERVALO_ESPERADO_HORAS,
                "intervalos_correctos": int(resumen_cont["intervalos_correctos"]),
                "intervalos_anomalos": int(resumen_cont["intervalos_anomalos"]),
                "horas_faltantes_estimadas": int(
                    resumen_cont["horas_faltantes_estimadas"]
                ),
                "porcentaje_continuidad": float(resumen_cont["porcentaje_continuidad"]),
            }
        ]
    )


def construir_tabla_nulos(df: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    registros = []
    nulos_core_total = 0

    for columna in df.columns:
        nulos = int(df.select(pl.col(columna).is_null().sum()).item())  # Cuenta nulos.
        porcentaje = (
            (nulos / df.height * 100.0) if df.height > 0 else 0.0
        )  # % de nulos.

        if columna in COLUMNAS_CORE:
            nulos_core_total += nulos  # Acumula nulos de columnas críticas.

        registros.append(
            {
                "columna": columna,
                "nulos": nulos,
                "porcentaje_nulos": porcentaje,
                "es_columna_core": columna in COLUMNAS_CORE,
            }
        )

    return pl.DataFrame(registros).sort("nulos", descending=True), nulos_core_total


def construir_tabla_descriptivos(
    df: pl.DataFrame, columnas_numericas: list[str]
) -> pl.DataFrame:
    registros = []

    for columna in columnas_numericas:
        serie = df[columna].drop_nulls().to_numpy()  # Serie limpia sin nulos.

        if serie.size == 0:
            continue

        registros.append(
            {
                "columna": columna,
                "conteo": int(serie.size),
                "media": float(np.mean(serie)),
                "desv_std": float(np.std(serie, ddof=1)) if serie.size > 1 else 0.0,
                "minimo": float(np.min(serie)),
                "q1": float(np.quantile(serie, 0.25)),
                "mediana": float(np.quantile(serie, 0.50)),
                "q3": float(np.quantile(serie, 0.75)),
                "maximo": float(np.max(serie)),
                "rango": float(np.max(serie) - np.min(serie)),
            }
        )

    return pl.DataFrame(registros).sort("columna")


def construir_tabla_continuidad_temporal(
    df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    base = (
        df.select("open_datetime_utc")
        .sort("open_datetime_utc")
        .with_columns(pl.col("open_datetime_utc").shift(1).alias("timestamp_anterior"))
        .with_columns(
            (
                (
                    pl.col("open_datetime_utc") - pl.col("timestamp_anterior")
                ).dt.total_minutes()
                / 60.0
            ).alias("delta_horas")
        )
    )  # Calcula distancia horaria entre una fila y la anterior.

    gaps = (
        base.filter(pl.col("timestamp_anterior").is_not_null())
        .filter(pl.col("delta_horas") != INTERVALO_ESPERADO_HORAS)
        .with_columns(
            pl.when(pl.col("delta_horas") > INTERVALO_ESPERADO_HORAS)
            .then((pl.col("delta_horas") - INTERVALO_ESPERADO_HORAS).round(0))
            .otherwise(0.0)
            .alias("horas_faltantes_estimadas")
        )
    )  # Guarda los saltos temporales anómalos.

    total_intervalos = max(df.height - 1, 0)  # Comparaciones posibles entre timestamps.
    intervalos_correctos = (
        int(base.filter(pl.col("delta_horas") == INTERVALO_ESPERADO_HORAS).height)
        if total_intervalos > 0
        else 0
    )
    intervalos_anomalos = (
        total_intervalos - intervalos_correctos
    )  # Intervalos no esperados.
    porcentaje_continuidad = (
        intervalos_correctos / total_intervalos * 100.0
        if total_intervalos > 0
        else 100.0
    )

    resumen = pl.DataFrame(
        [
            {
                "total_intervalos_evaluados": total_intervalos,
                "intervalos_correctos": intervalos_correctos,
                "intervalos_anomalos": intervalos_anomalos,
                "horas_faltantes_estimadas": (
                    int(
                        gaps.select(pl.col("horas_faltantes_estimadas").sum()).item()
                        or 0
                    )
                    if gaps.height > 0
                    else 0
                ),
                "timestamps_duplicados_estimados": int(
                    gaps.filter(pl.col("delta_horas") == 0).height
                ),
                "porcentaje_continuidad": porcentaje_continuidad,
            }
        ]
    )

    if gaps.height == 0:
        gaps = pl.DataFrame(
            schema={
                "open_datetime_utc": pl.Datetime,
                "timestamp_anterior": pl.Datetime,
                "delta_horas": pl.Float64,
                "horas_faltantes_estimadas": pl.Float64,
            }
        )  # Deja estructura vacía si no hay anomalías.

    return resumen, gaps


def construir_tabla_histogramas(
    df: pl.DataFrame,
    columnas: list[str],
    bins: int,
) -> pl.DataFrame:
    registros = []

    for columna in columnas:
        serie = df[columna].drop_nulls().to_numpy()  # Serie numérica sin nulos.
        if serie.size == 0:
            continue

        conteos, bordes = np.histogram(serie, bins=bins)  # Histograma con numpy.
        for indice, conteo in enumerate(conteos):
            registros.append(
                {
                    "columna": columna,
                    "bin_indice": int(indice),
                    "bin_inicio": float(bordes[indice]),
                    "bin_fin": float(bordes[indice + 1]),
                    "frecuencia": int(conteo),
                }
            )

    return pl.DataFrame(registros)


def construir_tabla_boxplot(df: pl.DataFrame, columnas: list[str]) -> pl.DataFrame:
    registros = []

    for columna in columnas:
        serie = df[columna].drop_nulls().to_numpy()  # Serie sin nulos.
        if serie.size == 0:
            continue

        q1 = float(np.quantile(serie, 0.25))
        q2 = float(np.quantile(serie, 0.50))
        q3 = float(np.quantile(serie, 0.75))
        iqr = q3 - q1
        lim_inf = q1 - 1.5 * iqr
        lim_sup = q3 + 1.5 * iqr
        outliers = int(np.sum((serie < lim_inf) | (serie > lim_sup)))

        registros.append(
            {
                "columna": columna,
                "minimo": float(np.min(serie)),
                "q1": q1,
                "mediana": q2,
                "q3": q3,
                "maximo": float(np.max(serie)),
                "iqr": float(iqr),
                "limite_inferior": float(lim_inf),
                "limite_superior": float(lim_sup),
                "cantidad_outliers": outliers,
                "porcentaje_outliers": (outliers / serie.size * 100.0),
            }
        )

    return pl.DataFrame(registros).sort("columna")


def correlacion_segura(
    df: pl.DataFrame, columna_x: str, columna_y: str
) -> float | None:
    if columna_x not in df.columns or columna_y not in df.columns:
        return None  # Si alguna columna no existe, no calcula correlación.

    if columna_x == columna_y:
        serie = df[columna_x].drop_nulls().to_numpy()
        if serie.size == 0:
            return None  # Si no hay datos, devuelve nulo.
        return 1.0  # La correlación de una variable consigo misma es 1.

    pares = df.select(
        [
            pl.col(columna_x).alias("x"),
            pl.col(columna_y).alias("y"),
        ]
    ).drop_nulls()  # Renombra temporalmente para evitar nombres duplicados en Polars.

    if pares.height < 2:
        return None  # Si no hay suficientes pares válidos, no calcula correlación.

    x = pares["x"].to_numpy()
    y = pares["y"].to_numpy()

    mascara_validos = np.isfinite(x) & np.isfinite(y)  # Elimina NaN e infinitos.
    x = x[mascara_validos]
    y = y[mascara_validos]

    if x.size < 2 or y.size < 2:
        return None

    if np.std(x) == 0 or np.std(y) == 0:
        return None  # Si una variable es constante, la correlación no es útil.

    return float(np.corrcoef(x, y)[0, 1])


def construir_tabla_correlacion_larga(
    df: pl.DataFrame, columnas: list[str]
) -> pl.DataFrame:
    registros = []

    columnas_unicas = list(dict.fromkeys(columnas))  # Elimina duplicados por seguridad.

    for columna_x in columnas_unicas:
        for columna_y in columnas_unicas:
            correlacion = correlacion_segura(df, columna_x, columna_y)

            registros.append(
                {
                    "columna_x": columna_x,
                    "columna_y": columna_y,
                    "correlacion": correlacion,
                }
            )

    return pl.DataFrame(registros)


def construir_tabla_series_muestreadas(
    df: pl.DataFrame,
    max_puntos: int,
) -> pl.DataFrame:
    paso = max(1, math.ceil(df.height / max_puntos))  # Salto para no saturar figuras.
    muestreo = (
        df.with_row_count("indice_fila")
        .filter((pl.col("indice_fila") % paso) == 0)
        .select(
            [
                "open_datetime_utc",
                "close",
                "volume",
                "return_1h",
                "volatilidad_24h",
                "periodo_mes",
            ]
        )
    )
    return muestreo


def construir_tabla_close_mensual(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.group_by("periodo_mes")
        .agg(
            [
                pl.min("open_datetime_utc").alias("fecha_inicio_mes"),
                pl.max("open_datetime_utc").alias("fecha_fin_mes"),
                pl.len().alias("filas_mes"),
                pl.mean("close").alias("close_promedio"),
                pl.median("close").alias("close_mediana"),
                pl.std("close").alias("close_desv_std"),
                pl.mean("volume").alias("volume_promedio"),
                pl.mean("return_1h").alias("return_promedio_1h"),
                pl.std("log_return_1h").alias("desv_std_log_return_1h"),
                pl.mean("volatilidad_24h").alias("volatilidad_promedio_24h"),
            ]
        )
        .sort("periodo_mes")
    )


def construir_tabla_estabilidad_mensual(
    tabla_close_mensual: pl.DataFrame,
) -> pl.DataFrame:
    return tabla_close_mensual.select(
        [
            "periodo_mes",
            "filas_mes",
            "desv_std_log_return_1h",
            "volatilidad_promedio_24h",
            "close_desv_std",
            "return_promedio_1h",
        ]
    ).sort("periodo_mes")


def construir_tabla_eventos_extremos(df: pl.DataFrame, top_n: int) -> pl.DataFrame:
    columnas_disponibles = [
        columna
        for columna in [
            "open_datetime_utc",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "return_1h",
            "log_return_1h",
            "volatilidad_24h",
            "regimen_mercado",
            "periodo_mes",
        ]
        if columna in df.columns
    ]

    return (
        df.filter(pl.col("return_1h").is_not_null())
        .with_columns(pl.col("return_1h").abs().alias("abs_return_1h"))
        .sort("abs_return_1h", descending=True)
        .select(columnas_disponibles + ["abs_return_1h"])
        .head(top_n)
    )


def construir_tablas_dispersion(
    df: pl.DataFrame, max_puntos: int
) -> tuple[pl.DataFrame, pl.DataFrame]:
    paso = max(1, math.ceil(df.height / max_puntos))  # Muestreo de dispersión.

    dispersion_close_volume = (
        df.with_row_count("indice_fila")
        .filter((pl.col("indice_fila") % paso) == 0)
        .select(["open_datetime_utc", "close", "volume", "periodo_mes"])
        .drop_nulls()
    )

    dispersion_return_volatilidad = (
        df.with_row_count("indice_fila")
        .filter((pl.col("indice_fila") % paso) == 0)
        .select(["open_datetime_utc", "return_1h", "volatilidad_24h", "periodo_mes"])
        .drop_nulls()
    )

    return dispersion_close_volume, dispersion_return_volatilidad


def construir_tabla_indicadores_modelado(
    df: pl.DataFrame,
    tabla_nulos: pl.DataFrame,
    continuidad_resumen: pl.DataFrame,
) -> pl.DataFrame:
    nulos_core_total = int(
        tabla_nulos.filter(pl.col("es_columna_core") == True)
        .select(pl.col("nulos").sum())
        .item()
        or 0
    )
    continuidad = continuidad_resumen.row(0, named=True)
    timestamps_duplicados = int(
        df.height - df.unique(subset=["open_datetime_utc"]).height
    )

    serie_close = (
        df["close"].drop_nulls().to_numpy() if "close" in df.columns else np.array([])
    )
    serie_return = (
        df["return_1h"].drop_nulls().to_numpy()
        if "return_1h" in df.columns
        else np.array([])
    )

    close_variabilidad = (
        float(np.std(serie_close, ddof=1)) if serie_close.size > 1 else 0.0
    )
    return_variabilidad = (
        float(np.std(serie_return, ddof=1)) if serie_return.size > 1 else 0.0
    )

    apto_para_modelado = (
        df.height >= 1000
        and nulos_core_total == 0
        and timestamps_duplicados == 0
        and float(continuidad["porcentaje_continuidad"]) >= 99.0
        and close_variabilidad > 0
    )  # Regla heurística de aptitud para modelado.

    registros = [
        {
            "indicador": "filas_totales",
            "valor": str(df.height),
            "interpretacion": "Cantidad total de observaciones Gold disponibles para modelado.",
        },
        {
            "indicador": "nulos_columnas_core",
            "valor": str(nulos_core_total),
            "interpretacion": "Debe tender a cero en open, high, low, close, volume y timestamp.",
        },
        {
            "indicador": "timestamps_duplicados",
            "valor": str(timestamps_duplicados),
            "interpretacion": "Debe ser cero para evitar ambiguedad temporal.",
        },
        {
            "indicador": "porcentaje_continuidad",
            "valor": f"{float(continuidad['porcentaje_continuidad']):.4f}",
            "interpretacion": "Porcentaje de intervalos horarios correctos frente al total evaluado.",
        },
        {
            "indicador": "horas_faltantes_estimadas",
            "valor": str(int(continuidad["horas_faltantes_estimadas"])),
            "interpretacion": "Cantidad estimada de horas ausentes detectadas por gaps temporales.",
        },
        {
            "indicador": "variabilidad_close",
            "valor": f"{close_variabilidad:.8f}",
            "interpretacion": "Debe ser mayor a cero para que exista señal util en la variable close.",
        },
        {
            "indicador": "variabilidad_return_1h",
            "valor": f"{return_variabilidad:.8f}",
            "interpretacion": "Debe ser mayor a cero para modelar dinamica de retornos.",
        },
        {
            "indicador": "apto_para_modelado",
            "valor": "si" if apto_para_modelado else "revisar",
            "interpretacion": "Resultado heuristico basado en continuidad, nulos, duplicados y variabilidad.",
        },
    ]

    return pl.DataFrame(registros)


# =========================================================
# FIGURAS PNG
# =========================================================
def crear_figura_serie_tiempo(
    tabla_series: pl.DataFrame,
    columna: str,
    titulo: str,
    nombre_archivo: str,
    ylabel: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(14, 5))
    x = tabla_series["open_datetime_utc"].to_list()
    y = tabla_series[columna].to_list()
    ax.plot(x, y)
    ax.set_title(titulo)
    ax.set_xlabel("fecha")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    return guardar_figura(fig, nombre_archivo)


def crear_figura_histograma(
    df: pl.DataFrame,
    columna: str,
    bins: int,
    titulo: str,
    nombre_archivo: str,
) -> Path:
    serie = df[columna].drop_nulls().to_numpy()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(serie, bins=bins)
    ax.set_title(titulo)
    ax.set_xlabel(columna)
    ax.set_ylabel("frecuencia")
    ax.grid(True, alpha=0.3)
    return guardar_figura(fig, nombre_archivo)


def crear_figura_boxplots(
    df: pl.DataFrame, columnas: list[str], nombre_archivo: str
) -> Path:
    series = [
        df[columna].drop_nulls().to_numpy()
        for columna in columnas
        if len(df[columna].drop_nulls()) > 0
    ]
    etiquetas = [columna for columna in columnas if len(df[columna].drop_nulls()) > 0]

    fig, ax = plt.subplots(figsize=(14, 6))

    if len(series) == 0:
        ax.text(
            0.5,
            0.5,
            "No hay datos suficientes para boxplots",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title("Boxplots de variables seleccionadas - Gold 1h")
        return guardar_figura(fig, nombre_archivo)

    ax.boxplot(series, showfliers=True)
    ax.set_title("Boxplots de variables seleccionadas - Gold 1h")
    ax.set_xlabel("variable")
    ax.set_ylabel("valor")
    ax.set_xticks(range(1, len(etiquetas) + 1))
    ax.set_xticklabels(etiquetas, rotation=45, ha="right")
    ax.grid(True, alpha=0.3)
    return guardar_figura(fig, nombre_archivo)


def crear_figura_correlacion(
    tabla_correlacion: pl.DataFrame,
    columnas: list[str],
    nombre_archivo: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(10, 8))

    if len(columnas) == 0:
        ax.text(
            0.5,
            0.5,
            "No hay columnas suficientes para matriz de correlacion",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title("Matriz de correlacion - Gold 1h")
        return guardar_figura(fig, nombre_archivo)

    matriz = np.full((len(columnas), len(columnas)), np.nan, dtype=float)

    for i, columna_x in enumerate(columnas):
        for j, columna_y in enumerate(columnas):
            resultado = tabla_correlacion.filter(
                (pl.col("columna_x") == columna_x) & (pl.col("columna_y") == columna_y)
            ).select("correlacion")

            if resultado.height == 0:
                valor = None
            else:
                valor = resultado.item()

            matriz[i, j] = np.nan if valor is None else float(valor)

    imagen = ax.imshow(matriz, aspect="auto")
    ax.set_title("Matriz de correlacion - Gold 1h")
    ax.set_xticks(range(len(columnas)))
    ax.set_yticks(range(len(columnas)))
    ax.set_xticklabels(columnas, rotation=45, ha="right")
    ax.set_yticklabels(columnas)

    for i in range(len(columnas)):
        for j in range(len(columnas)):
            valor = matriz[i, j]
            if not np.isnan(valor):
                ax.text(j, i, f"{valor:.2f}", ha="center", va="center", fontsize=8)

    fig.colorbar(imagen, ax=ax, fraction=0.046, pad=0.04)
    return guardar_figura(fig, nombre_archivo)


def crear_figura_dispersion(
    tabla: pl.DataFrame,
    columna_x: str,
    columna_y: str,
    titulo: str,
    nombre_archivo: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(tabla[columna_x].to_list(), tabla[columna_y].to_list(), alpha=0.5, s=10)
    ax.set_title(titulo)
    ax.set_xlabel(columna_x)
    ax.set_ylabel(columna_y)
    ax.grid(True, alpha=0.3)
    return guardar_figura(fig, nombre_archivo)


def crear_figura_mensual(
    tabla_mensual: pl.DataFrame,
    columna_valor: str,
    titulo: str,
    ylabel: str,
    nombre_archivo: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(14, 5))

    if tabla_mensual.height == 0:
        ax.text(
            0.5,
            0.5,
            "No hay datos suficientes para la figura mensual",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title(titulo)
        return guardar_figura(fig, nombre_archivo)

    periodos = tabla_mensual["periodo_mes"].to_list()
    valores = tabla_mensual[columna_valor].to_list()
    x = np.arange(len(periodos))

    ax.plot(x, valores, marker="o", linewidth=1)
    ax.set_title(titulo)
    ax.set_xlabel("periodo_mes")
    ax.set_ylabel(ylabel)

    paso_ticks = max(1, math.ceil(len(periodos) / 12))
    ax.set_xticks(x[::paso_ticks])
    ax.set_xticklabels(periodos[::paso_ticks], rotation=45, ha="right")
    ax.grid(True, alpha=0.3)
    return guardar_figura(fig, nombre_archivo)


def crear_figura_eventos_extremos(
    tabla_extremos: pl.DataFrame, nombre_archivo: str
) -> Path:
    fig, ax = plt.subplots(figsize=(14, 6))

    if tabla_extremos.height == 0:
        ax.text(
            0.5,
            0.5,
            "No hay eventos extremos para graficar",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title("Eventos extremos por retorno absoluto - Gold 1h")
        return guardar_figura(fig, nombre_archivo)

    etiquetas = [str(valor) for valor in tabla_extremos["open_datetime_utc"].to_list()]
    valores = tabla_extremos["abs_return_1h"].to_list()
    x = np.arange(len(etiquetas))

    ax.bar(x, valores)
    ax.set_title("Eventos extremos por retorno absoluto - Gold 1h")
    ax.set_xlabel("timestamp")
    ax.set_ylabel("abs_return_1h")

    paso_ticks = max(1, math.ceil(len(etiquetas) / 10))
    ax.set_xticks(x[::paso_ticks])
    ax.set_xticklabels(etiquetas[::paso_ticks], rotation=45, ha="right")
    ax.grid(True, alpha=0.3)
    return guardar_figura(fig, nombre_archivo)


# =========================================================
# RESUMEN NARRATIVO TXT
# =========================================================
def redactar_resumen_txt(
    ruta_gold: Path,
    tabla_estado: pl.DataFrame,
    tabla_nulos: pl.DataFrame,
    continuidad_resumen: pl.DataFrame,
    tabla_estables: pl.DataFrame,
    tabla_ruidosos: pl.DataFrame,
    tabla_bajos: pl.DataFrame,
    tabla_altos: pl.DataFrame,
    tabla_eventos_extremos: pl.DataFrame,
    tabla_indicadores: pl.DataFrame,
) -> None:
    estado = tabla_estado.row(0, named=True)
    indicador_apto = (
        tabla_indicadores.filter(pl.col("indicador") == "apto_para_modelado")
        .select("valor")
        .item()
    )

    top_nulos = tabla_nulos.head(5)
    primer_estable = tabla_estables.head(1)
    primer_ruidoso = tabla_ruidosos.head(1)
    primer_bajo = tabla_bajos.head(1)
    primer_alto = tabla_altos.head(1)
    primer_extremo = tabla_eventos_extremos.head(1)

    lineas = []
    lineas.append("RESUMEN NARRATIVO DEL ANALISIS EXPLORATORIO - CAPA GOLD 1H")
    lineas.append("=" * 78)
    lineas.append(f"Fecha de ejecucion: {datetime.now().isoformat(timespec='seconds')}")
    lineas.append(f"Archivo analizado: {ruta_gold}")
    lineas.append("")
    lineas.append("1. Estado general del dataset")
    lineas.append(
        f"- Filas: {estado['filas']:,} | Columnas: {estado['columnas']} | Rango temporal: {estado['fecha_minima']} a {estado['fecha_maxima']}"
    )
    lineas.append(
        f"- Continuidad temporal: {float(estado['porcentaje_continuidad']):.4f}% de intervalos horarios correctos."
    )
    lineas.append(
        f"- Horas faltantes estimadas: {int(estado['horas_faltantes_estimadas'])} | Timestamps duplicados: {int(estado['timestamps_duplicados'])}"
    )
    lineas.append("")
    lineas.append("2. Calidad de datos y nulos")
    if top_nulos.height > 0:
        for fila in top_nulos.iter_rows(named=True):
            lineas.append(
                f"- Columna {fila['columna']}: {fila['nulos']} nulos ({float(fila['porcentaje_nulos']):.4f}%)."
            )
    lineas.append(
        "- Nota: si aparecen nulos iniciales en return_1h, log_return_1h, sma_24h, sma_168h o volatilidad_24h, son esperables por el calentamiento de ventanas y rezagos."
    )
    lineas.append("")
    lineas.append("3. Comportamiento del close, retornos y volatilidad")
    if primer_bajo.height > 0:
        fila = primer_bajo.row(0, named=True)
        lineas.append(
            f"- Periodo con close promedio mas bajo: {fila['periodo_mes']} con {float(fila['close_promedio']):.6f}."
        )
    if primer_alto.height > 0:
        fila = primer_alto.row(0, named=True)
        lineas.append(
            f"- Periodo con close promedio mas alto: {fila['periodo_mes']} con {float(fila['close_promedio']):.6f}."
        )
    if primer_estable.height > 0:
        fila = primer_estable.row(0, named=True)
        lineas.append(
            f"- Mes mas estable: {fila['periodo_mes']} con desv_std_log_return_1h = {float(fila['desv_std_log_return_1h']):.8f}."
        )
    if primer_ruidoso.height > 0:
        fila = primer_ruidoso.row(0, named=True)
        lineas.append(
            f"- Mes mas ruidoso: {fila['periodo_mes']} con desv_std_log_return_1h = {float(fila['desv_std_log_return_1h']):.8f}."
        )
    if primer_extremo.height > 0:
        fila = primer_extremo.row(0, named=True)
        lineas.append(
            f"- Evento extremo principal: {fila['open_datetime_utc']} con abs_return_1h = {float(fila['abs_return_1h']):.8f}."
        )
    lineas.append("")
    lineas.append("4. Aptitud de Gold para modelado")
    lineas.append(
        f"- Resultado heuristico: {indicador_apto}. Este indicador resume continuidad, nulos, duplicados y variabilidad del close."
    )
    lineas.append(
        "- La capa Gold es util para modelado porque ya esta agregada a la frecuencia analitica 1h, conserva OHLCV, incluye retornos y volatilidad, y permite construir ventanas temporales para deep learning o modelos estadisticos."
    )
    lineas.append("")
    lineas.append("5. Rutas de salida")
    lineas.append(f"- Tablas CSV: {CARPETA_TABLAS}")
    lineas.append(f"- Figuras PNG: {CARPETA_FIGURAS}")
    lineas.append(f"- Resumen TXT: {RUTA_RESUMEN}")
    lineas.append("=" * 78)

    RUTA_RESUMEN.write_text("\n".join(lineas), encoding="utf-8")


# =========================================================
# FUNCION PRINCIPAL
# =========================================================
def main() -> None:
    args = parse_args()  # Lee argumentos enviados por PowerShell.
    asegurar_carpetas()  # Crea carpetas de salida si no existen.

    ruta_gold = resolver_ruta_gold(args.archivo_gold)  # Ubica el archivo Gold.
    df = leer_gold(ruta_gold)  # Lee el parquet Gold.
    df = enriquecer_gold(df)  # Asegura retornos, volatilidad y columnas calendario.

    imprimir_bloque("GENERANDO TABLAS DEL ANALISIS GOLD 1H")
    columnas_numericas = seleccionar_columnas_numericas(
        df
    )  # Selecciona variables numéricas.

    tabla_nulos, nulos_core_total = construir_tabla_nulos(df)
    continuidad_resumen, continuidad_gaps = construir_tabla_continuidad_temporal(df)
    tabla_estado = construir_tabla_estado_dataset(
        df=df,
        ruta_gold=ruta_gold,
        continuidad_resumen=continuidad_resumen,
        nulos_core_total=nulos_core_total,
    )
    tabla_descriptivos = construir_tabla_descriptivos(df, columnas_numericas)
    tabla_histogramas = construir_tabla_histogramas(
        df, columnas_numericas, bins=args.bins
    )
    tabla_boxplot = construir_tabla_boxplot(df, columnas_numericas)
    tabla_correlacion = construir_tabla_correlacion_larga(df, columnas_numericas)
    tabla_series = construir_tabla_series_muestreadas(
        df, max_puntos=args.max_puntos_figura
    )
    tabla_close_mensual = construir_tabla_close_mensual(df)
    tabla_estabilidad_mensual = construir_tabla_estabilidad_mensual(tabla_close_mensual)

    tabla_estables = tabla_estabilidad_mensual.sort(
        "desv_std_log_return_1h", descending=False, nulls_last=True
    ).head(
        10
    )  # 10 meses más estables.

    tabla_ruidosos = tabla_estabilidad_mensual.sort(
        "desv_std_log_return_1h", descending=True, nulls_last=True
    ).head(
        10
    )  # 10 meses más ruidosos.

    tabla_bajos = tabla_close_mensual.sort(
        "close_promedio", descending=False, nulls_last=True
    ).head(
        10
    )  # 10 periodos con close promedio más bajo.

    tabla_altos = tabla_close_mensual.sort(
        "close_promedio", descending=True, nulls_last=True
    ).head(
        10
    )  # 10 periodos con close promedio más alto.

    tabla_eventos_extremos = construir_tabla_eventos_extremos(
        df, top_n=args.top_extremos
    )  # Retornos absolutos extremos.

    tabla_dispersion_close_volume, tabla_dispersion_return_volatilidad = (
        construir_tablas_dispersion(df, max_puntos=args.max_puntos_figura)
    )

    tabla_indicadores = construir_tabla_indicadores_modelado(
        df=df,
        tabla_nulos=tabla_nulos,
        continuidad_resumen=continuidad_resumen,
    )

    rutas_tablas = [
        guardar_csv(tabla_estado, "tabla_estado_dataset_gold_1h.csv"),
        guardar_csv(tabla_nulos, "tabla_nulos_gold_1h.csv"),
        guardar_csv(tabla_descriptivos, "tabla_descriptivos_gold_1h.csv"),
        guardar_csv(
            continuidad_resumen, "tabla_resumen_continuidad_temporal_gold_1h.csv"
        ),
        guardar_csv(continuidad_gaps, "tabla_gaps_continuidad_temporal_gold_1h.csv"),
        guardar_csv(tabla_histogramas, "tabla_histogramas_gold_1h.csv"),
        guardar_csv(tabla_boxplot, "tabla_boxplot_gold_1h.csv"),
        guardar_csv(tabla_series, "tabla_series_muestreadas_gold_1h.csv"),
        guardar_csv(tabla_correlacion, "tabla_correlacion_larga_gold_1h.csv"),
        guardar_csv(tabla_close_mensual, "tabla_close_promedio_mensual_gold_1h.csv"),
        guardar_csv(tabla_estabilidad_mensual, "tabla_estabilidad_mensual_gold_1h.csv"),
        guardar_csv(tabla_estables, "tabla_top_10_meses_mas_estables_gold_1h.csv"),
        guardar_csv(tabla_ruidosos, "tabla_top_10_meses_mas_ruidosos_gold_1h.csv"),
        guardar_csv(tabla_bajos, "tabla_top_10_periodos_close_mas_bajos_gold_1h.csv"),
        guardar_csv(tabla_altos, "tabla_top_10_periodos_close_mas_altos_gold_1h.csv"),
        guardar_csv(tabla_eventos_extremos, "tabla_eventos_extremos_gold_1h.csv"),
        guardar_csv(
            tabla_dispersion_close_volume,
            "tabla_dispersion_close_vs_volume_gold_1h.csv",
        ),
        guardar_csv(
            tabla_dispersion_return_volatilidad,
            "tabla_dispersion_return_vs_volatilidad_gold_1h.csv",
        ),
        guardar_csv(tabla_indicadores, "tabla_indicadores_modelado_gold_1h.csv"),
    ]

    print(f"Tablas generadas: {len(rutas_tablas)}")
    for ruta in rutas_tablas:
        print(f"  - {ruta}")

    imprimir_bloque("GENERANDO FIGURAS PNG PARA TESIS")

    columnas_boxplot = [
        columna
        for columna in [
            "close",
            "volume",
            "return_1h",
            "volatilidad_24h",
            "rango_hl",
            "cuerpo_oc",
        ]
        if columna in df.columns
    ]  # Variables elegidas para boxplots.

    columnas_correlacion = [
        columna
        for columna in [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "number_of_trades",
            "rango_hl",
            "cuerpo_oc",
            "return_1h",
            "log_return_1h",
            "volatilidad_24h",
        ]
        if columna in df.columns
    ]  # Variables elegidas para mapa de correlación.

    columnas_correlacion = list(dict.fromkeys(columnas_correlacion))  # Seguridad extra.

    rutas_figuras = [
        crear_figura_serie_tiempo(
            tabla_series,
            "close",
            "Serie temporal muestreada de close - Gold 1h",
            "fig_01_close_muestreado_gold_1h.png",
            "close",
        ),
        crear_figura_serie_tiempo(
            tabla_series.filter(pl.col("return_1h").is_not_null()),
            "return_1h",
            "Serie temporal muestreada de return_1h - Gold 1h",
            "fig_02_return_1h_muestreado_gold_1h.png",
            "return_1h",
        ),
        crear_figura_serie_tiempo(
            tabla_series.filter(pl.col("volatilidad_24h").is_not_null()),
            "volatilidad_24h",
            "Serie temporal muestreada de volatilidad_24h - Gold 1h",
            "fig_03_volatilidad_24h_muestreada_gold_1h.png",
            "volatilidad_24h",
        ),
        crear_figura_histograma(
            df,
            "close",
            args.bins,
            "Histograma de close - Gold 1h",
            "fig_04_histograma_close_gold_1h.png",
        ),
        crear_figura_histograma(
            df.filter(pl.col("return_1h").is_not_null()),
            "return_1h",
            args.bins,
            "Histograma de return_1h - Gold 1h",
            "fig_05_histograma_return_1h_gold_1h.png",
        ),
        crear_figura_boxplots(
            df,
            columnas_boxplot,
            "fig_06_boxplots_gold_1h.png",
        ),
        crear_figura_correlacion(
            tabla_correlacion,
            columnas_correlacion,
            "fig_07_correlacion_gold_1h.png",
        ),
        crear_figura_dispersion(
            tabla_dispersion_close_volume,
            "close",
            "volume",
            "Dispersion close vs volume - Gold 1h",
            "fig_08_dispersion_close_vs_volume_gold_1h.png",
        ),
        crear_figura_dispersion(
            tabla_dispersion_return_volatilidad,
            "return_1h",
            "volatilidad_24h",
            "Dispersion return_1h vs volatilidad_24h - Gold 1h",
            "fig_09_dispersion_return_vs_volatilidad_gold_1h.png",
        ),
        crear_figura_mensual(
            tabla_close_mensual,
            "close_promedio",
            "Close promedio mensual - Gold 1h",
            "close_promedio",
            "fig_10_close_promedio_mensual_gold_1h.png",
        ),
        crear_figura_mensual(
            tabla_estabilidad_mensual,
            "desv_std_log_return_1h",
            "Estabilidad mensual por desviacion estandar de log_return_1h - Gold 1h",
            "desv_std_log_return_1h",
            "fig_11_estabilidad_mensual_gold_1h.png",
        ),
        crear_figura_eventos_extremos(
            tabla_eventos_extremos,
            "fig_12_eventos_extremos_gold_1h.png",
        ),
    ]

    print(f"Figuras generadas: {len(rutas_figuras)}")
    for ruta in rutas_figuras:
        print(f"  - {ruta}")

    redactar_resumen_txt(
        ruta_gold=ruta_gold,
        tabla_estado=tabla_estado,
        tabla_nulos=tabla_nulos,
        continuidad_resumen=continuidad_resumen,
        tabla_estables=tabla_estables,
        tabla_ruidosos=tabla_ruidosos,
        tabla_bajos=tabla_bajos,
        tabla_altos=tabla_altos,
        tabla_eventos_extremos=tabla_eventos_extremos,
        tabla_indicadores=tabla_indicadores,
    )

    imprimir_bloque("RESUMEN EN CONSOLA")
    estado = tabla_estado.row(0, named=True)
    print(f"Filas analizadas: {estado['filas']:,}")
    print(f"Columnas analizadas: {estado['columnas']}")
    print(f"Fecha minima: {estado['fecha_minima']}")
    print(f"Fecha maxima: {estado['fecha_maxima']}")
    print(f"Porcentaje de continuidad: {float(estado['porcentaje_continuidad']):.4f}%")
    print(f"Nulos en columnas core: {int(estado['nulos_columnas_core'])}")
    print(f"Timestamps duplicados: {int(estado['timestamps_duplicados'])}")
    print(f"Resumen TXT: {RUTA_RESUMEN}")

    imprimir_bloque("ANALISIS GOLD 1H FINALIZADO")
    print(f"Tablas CSV en: {CARPETA_TABLAS}")
    print(f"Figuras PNG en: {CARPETA_FIGURAS}")
    print(f"Resumen TXT en: {RUTA_RESUMEN}")


if __name__ == "__main__":
    main()  # Ejecuta todo el análisis.
