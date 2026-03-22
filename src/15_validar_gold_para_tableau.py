from __future__ import annotations  # Permite usar anotaciones modernas.

from pathlib import Path  # Permite manejar rutas del proyecto.
from datetime import datetime  # Permite registrar fecha y hora.

import polars as pl  # Permite leer y validar el parquet.


PROYECTO_ROOT = Path(__file__).resolve().parent.parent  # Define la raíz del proyecto.
RUTA_GOLD = (
    PROYECTO_ROOT
    / "data"
    / "gold"
    / "spot"
    / "BTCUSDT"
    / "1h"
    / "btcusdt_spot_1h_gold_2019_2026.parquet"
)  # Define la ruta Gold.
RUTA_REPORTE = (
    PROYECTO_ROOT / "logs" / "reporte_validacion_gold_tableau.txt"
)  # Define la ruta del reporte.


def es_tipo_no_plano(tipo: object) -> bool:  # Detecta tipos incompatibles con Tableau.
    texto = str(tipo).upper()  # Convierte el tipo a texto.
    return any(
        patron in texto for patron in ["LIST", "STRUCT", "ARRAY", "OBJECT", "MAP"]
    )  # Busca tipos complejos.


def main() -> None:  # Ejecuta la validación de Gold.
    if not RUTA_GOLD.exists():  # Verifica existencia del archivo Gold.
        raise FileNotFoundError(
            f"No existe el archivo Gold: {RUTA_GOLD}"
        )  # Lanza un error claro.
    df = pl.read_parquet(RUTA_GOLD)  # Lee el parquet Gold.
    lineas = []  # Guarda el contenido del reporte.
    lineas.append("VALIDACION GOLD PARA TABLEAU")  # Añade el título del reporte.
    lineas.append("=" * 80)  # Añade un separador visual.
    lineas.append(
        f'fecha_ejecucion: {datetime.now().isoformat(timespec="seconds")}'
    )  # Registra la fecha.
    lineas.append(f"filas: {df.height:,}")  # Registra la cantidad de filas.
    lineas.append(f"columnas: {df.width}")  # Registra la cantidad de columnas.
    lineas.append("schema_detectado:")  # Inicia la sección del esquema.
    columnas_no_planas = []  # Guarda columnas incompatibles.
    for nombre, tipo in df.schema.items():  # Recorre el esquema del DataFrame.
        lineas.append(f"- {nombre}: {tipo}")  # Añade la columna al reporte.
        if es_tipo_no_plano(tipo):  # Detecta tipos complejos.
            columnas_no_planas.append(f"{nombre}: {tipo}")  # Guarda la incidencia.
    if "open_datetime_utc" in df.columns:  # Verifica la columna temporal principal.
        duplicados = (
            df.group_by("open_datetime_utc").len().filter(pl.col("len") > 1)
        )  # Busca timestamps duplicados.
        lineas.append(
            f'fecha_minima: {df["open_datetime_utc"].min()}'
        )  # Registra la fecha mínima.
        lineas.append(
            f'fecha_maxima: {df["open_datetime_utc"].max()}'
        )  # Registra la fecha máxima.
        lineas.append(
            f"timestamps_duplicados: {duplicados.height}"
        )  # Registra el número de duplicados.
    columnas_clave = [
        c
        for c in ["open", "high", "low", "close", "volume", "regimen_mercado"]
        if c in df.columns
    ]  # Define columnas clave a revisar.
    if columnas_clave:  # Solo evalúa si existen columnas clave.
        resumen_nulos = df.select(
            [pl.col(c).is_null().sum().alias(c) for c in columnas_clave]
        )  # Cuenta nulos por columna clave.
        lineas.append("nulos_columnas_clave:")  # Inicia la sección de nulos.
        lineas.append(str(resumen_nulos))  # Añade el resumen de nulos.
    if columnas_no_planas:  # Informa columnas incompatibles si existen.
        lineas.append(
            "columnas_no_planas_detectadas:"
        )  # Inicia la sección de incompatibilidades.
        for item in columnas_no_planas:  # Recorre cada incidencia.
            lineas.append(f"- {item}")  # Añade la incidencia al reporte.
    else:  # Informa ausencia de incompatibilidades.
        lineas.append(
            "columnas_no_planas_detectadas: ninguna"
        )  # Confirma estructura plana.
    RUTA_REPORTE.parent.mkdir(
        parents=True, exist_ok=True
    )  # Garantiza la carpeta de logs.
    RUTA_REPORTE.write_text(
        "\n".join(lineas), encoding="utf-8"
    )  # Guarda el reporte en texto.
    print("=" * 80)  # Imprime separador visual.
    print("VALIDACION GOLD TERMINADA")  # Informa el fin del proceso.
    print(f"reporte: {RUTA_REPORTE}")  # Muestra la ruta del reporte.
    print("=" * 80)  # Imprime separador visual.


if __name__ == "__main__":  # Permite ejecutar el archivo directamente.
    main()  # Llama a la función principal.
