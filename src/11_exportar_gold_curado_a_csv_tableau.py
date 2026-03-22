from __future__ import annotations  # Permite usar anotaciones modernas

from pathlib import Path  # Permite manejar rutas del proyecto fácilmente
from datetime import datetime  # Permite registrar fecha y hora del proceso

import polars as pl  # Librería para leer Parquet y exportar CSV


# =========================================================
# CONFIGURACION GENERAL
# =========================================================
PROYECTO_ROOT = Path(__file__).resolve().parent.parent  # Raíz del proyecto

RUTA_GOLD = (
    PROYECTO_ROOT
    / "data"
    / "gold"
    / "spot"
    / "BTCUSDT"
    / "1h"
    / "btcusdt_spot_1h_gold_2019_2026.parquet"
)  # Ruta del Gold Parquet

CARPETA_TABLEAU = (
    PROYECTO_ROOT / "data" / "tableau"
)  # Carpeta donde se guardará el CSV para Tableau
CARPETA_TABLEAU.mkdir(parents=True, exist_ok=True)  # Crea carpeta si no existe

CARPETA_LOGS = PROYECTO_ROOT / "logs"  # Carpeta de logs
CARPETA_LOGS.mkdir(parents=True, exist_ok=True)  # Crea carpeta si no existe

RUTA_CSV = (
    CARPETA_TABLEAU / "btcusdt_spot_1h_gold_curado_tableau_2019_2026.csv"
)  # Archivo CSV final para Tableau

RUTA_RESUMEN = (
    CARPETA_LOGS / "resumen_exportacion_gold_tableau.txt"
)  # Resumen del proceso


# =========================================================
# FUNCIONES AUXILIARES
# =========================================================
def cargar_gold() -> pl.DataFrame:
    if not RUTA_GOLD.exists():  # Si no existe el Gold
        raise FileNotFoundError(
            f"No existe el archivo Gold esperado: {RUTA_GOLD}"
        )  # Lanza error claro

    print("=" * 80)  # Separador visual
    print("EXPORTACION DE GOLD CURADO A CSV PARA TABLEAU")  # Título
    print("=" * 80)  # Separador visual
    print(f"Leyendo Gold desde: {RUTA_GOLD}")  # Muestra ruta del Gold

    df = pl.read_parquet(RUTA_GOLD)  # Lee el Parquet Gold

    print(f"Filas leídas: {df.height:,}")  # Muestra cantidad de filas
    print(f"Columnas leídas: {df.width}")  # Muestra cantidad de columnas

    return df  # Devuelve el DataFrame leído


def seleccionar_columnas_tableau(df: pl.DataFrame) -> pl.DataFrame:
    if "anio" in df.columns and "año" not in df.columns:
        df = df.rename({"anio": "año"})  # Renombra año con tilde para Tableau.

    columnas_deseadas = [
        "open_datetime_utc",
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
        "sma_24h",
        "sma_168h",
        "volatilidad_24h",
        "volumen_sma_24h",
        "regimen_mercado",
        "año",
        "mes",
        "dia",
        "hora",
    ]  # Columnas útiles para Tableau

    columnas_presentes = [
        c for c in columnas_deseadas if c in df.columns
    ]  # Conserva solo las que realmente existen

    df = df.select(columnas_presentes)  # Selecciona columnas útiles
    return df  # Devuelve el DataFrame reducido


def ordenar_y_validar(df: pl.DataFrame) -> pl.DataFrame:
    if "open_datetime_utc" in df.columns:  # Si existe columna temporal
        df = df.sort("open_datetime_utc")  # Ordena por tiempo

        duplicados = (
            df.group_by("open_datetime_utc")  # Agrupa por timestamp
            .len()  # Cuenta filas por timestamp
            .filter(pl.col("len") > 1)  # Conserva duplicados
        )

        if duplicados.height > 0:  # Si hay duplicados
            raise ValueError(
                f"Se detectaron {duplicados.height:,} timestamps duplicados en Gold. "
                "Corrige eso antes de exportar a Tableau."
            )  # Lanza error si hay duplicados

    return df  # Devuelve el DataFrame validado


def convertir_tiempo_a_texto(df: pl.DataFrame) -> pl.DataFrame:
    if "open_datetime_utc" in df.columns:  # Si existe columna temporal
        dtype = str(df.schema["open_datetime_utc"]).upper()  # Detecta el tipo

        if "DATETIME" in dtype:  # Si es datetime
            df = df.with_columns(
                pl.col("open_datetime_utc")
                .dt.strftime("%Y-%m-%d %H:%M:%S")
                .alias("open_datetime_utc")
            )  # Convierte a texto ISO legible para CSV

        elif "DATE" in dtype:  # Si es date
            df = df.with_columns(
                pl.col("open_datetime_utc")
                .dt.strftime("%Y-%m-%d")
                .alias("open_datetime_utc")
            )  # Convierte a texto fecha

    return df  # Devuelve el DataFrame con fecha formateada


def guardar_csv(df: pl.DataFrame) -> None:
    print("-" * 80)  # Separador visual
    print("Guardando CSV curado para Tableau...")  # Mensaje de guardado

    df.write_csv(RUTA_CSV)  # Guarda el DataFrame en CSV

    tamano_mb = RUTA_CSV.stat().st_size / (1024 * 1024)  # Calcula tamaño del CSV

    print(f"CSV guardado en: {RUTA_CSV}")  # Muestra ruta final
    print(f"Tamaño aproximado del CSV: {tamano_mb:,.2f} MB")  # Muestra tamaño


def guardar_resumen(df: pl.DataFrame) -> None:
    contenido = []  # Lista donde se construirá el resumen

    contenido.append("RESUMEN EXPORTACION GOLD A CSV PARA TABLEAU")  # Título
    contenido.append("=" * 80)  # Separador
    contenido.append(
        f"Fecha de ejecución: {datetime.now().isoformat(timespec='seconds')}"
    )  # Fecha del proceso
    contenido.append(f"Archivo Gold origen: {RUTA_GOLD}")  # Ruta origen
    contenido.append(f"Archivo CSV destino: {RUTA_CSV}")  # Ruta destino
    contenido.append(f"Filas exportadas: {df.height:,}")  # Filas exportadas
    contenido.append(f"Columnas exportadas: {df.width}")  # Columnas exportadas
    contenido.append("Columnas incluidas:")  # Encabezado columnas

    for columna in df.columns:  # Recorre columnas
        contenido.append(f" - {columna}")  # Guarda nombre de columna

    contenido.append("=" * 80)  # Separador final

    RUTA_RESUMEN.write_text("\n".join(contenido), encoding="utf-8")  # Guarda resumen


# =========================================================
# FUNCION PRINCIPAL
# =========================================================
def main() -> None:
    df = cargar_gold()  # Lee el Gold
    df = seleccionar_columnas_tableau(df)  # Selecciona columnas útiles
    df = ordenar_y_validar(df)  # Ordena y revisa duplicados
    df = convertir_tiempo_a_texto(df)  # Convierte la fecha a texto legible
    guardar_csv(df)  # Guarda el CSV final
    guardar_resumen(df)  # Guarda el resumen del proceso

    print("-" * 80)  # Separador visual
    print(f"Filas exportadas a Tableau: {df.height:,}")  # Muestra filas exportadas
    print(f"Columnas exportadas a Tableau: {df.width}")  # Muestra columnas exportadas
    print(f"Resumen guardado en: {RUTA_RESUMEN}")  # Muestra ruta del resumen
    print("PROCESO TERMINADO")  # Fin del proceso
    print("=" * 80)  # Separador final


if __name__ == "__main__":
    main()  # Ejecuta el proceso principal
