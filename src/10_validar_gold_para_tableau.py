from __future__ import annotations  # Permite usar anotaciones modernas

from pathlib import Path  # Permite manejar rutas del proyecto fácilmente
from datetime import datetime  # Permite registrar fecha y hora del reporte

import polars as pl  # Librería para leer y validar el Parquet Gold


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
)  # Ruta esperada del archivo Gold

CARPETA_LOGS = PROYECTO_ROOT / "logs"  # Carpeta de logs
CARPETA_LOGS.mkdir(parents=True, exist_ok=True)  # Crea la carpeta si no existe

RUTA_REPORTE = (
    CARPETA_LOGS / "reporte_validacion_gold_para_tableau.txt"
)  # Reporte de validación


# =========================================================
# FUNCIONES AUXILIARES
# =========================================================
def es_tipo_no_plano(dtype: object) -> bool:
    texto = str(dtype).upper()  # Convierte el tipo a texto en mayúsculas
    patrones = ["LIST", "STRUCT", "ARRAY", "OBJECT", "MAP"]  # Tipos no planos
    return any(patron in texto for patron in patrones)  # Devuelve True si detecta uno


def detectar_columna_tiempo(columnas: list[str]) -> str | None:
    candidatas = [
        "open_datetime_utc",
        "timestamp",
        "datetime",
        "fecha_hora",
        "open_time",
        "date",
        "fecha",
    ]  # Posibles nombres de columna temporal

    for nombre in candidatas:  # Recorre candidatas
        if nombre in columnas:  # Si existe en el DataFrame
            return nombre  # Devuelve la columna encontrada

    return None  # Si no encuentra ninguna, devuelve None


def main() -> None:
    if not RUTA_GOLD.exists():  # Si el archivo Gold no existe
        raise FileNotFoundError(
            f"No existe el archivo Gold esperado: {RUTA_GOLD}"
        )  # Lanza error claro

    print("=" * 80)  # Separador visual
    print("VALIDACION DE GOLD PARA TABLEAU")  # Título del proceso
    print("=" * 80)  # Separador visual
    print(f"Ruta Gold: {RUTA_GOLD}")  # Muestra la ruta del archivo

    df = pl.read_parquet(RUTA_GOLD)  # Lee el Parquet Gold

    print(f"Filas: {df.height:,}")  # Muestra filas
    print(f"Columnas: {df.width}")  # Muestra columnas

    contenido = []  # Lista para construir el reporte txt
    contenido.append("REPORTE DE VALIDACION GOLD PARA TABLEAU")  # Título del reporte
    contenido.append("=" * 80)  # Separador
    contenido.append(
        f"Fecha de ejecución: {datetime.now().isoformat(timespec='seconds')}"
    )  # Fecha de ejecución
    contenido.append(f"Ruta Gold: {RUTA_GOLD}")  # Ruta del archivo
    contenido.append(f"Filas: {df.height:,}")  # Total de filas
    contenido.append(f"Columnas: {df.width}")  # Total de columnas
    contenido.append("")  # Línea vacía
    contenido.append("SCHEMA DETECTADO:")  # Encabezado schema

    print("-" * 80)  # Separador
    print("SCHEMA DETECTADO")  # Título schema
    print("-" * 80)  # Separador

    columnas_no_planas: list[tuple[str, str]] = []  # Lista de columnas no planas

    for nombre, dtype in df.schema.items():  # Recorre nombre y tipo de cada columna
        dtype_texto = str(dtype)  # Convierte tipo a texto
        print(f"{nombre}: {dtype_texto}")  # Imprime en consola
        contenido.append(f"{nombre}: {dtype_texto}")  # Guarda en reporte

        if es_tipo_no_plano(dtype):  # Si detecta tipo no plano
            columnas_no_planas.append((nombre, dtype_texto))  # Lo registra

    contenido.append("")  # Línea vacía

    print("-" * 80)  # Separador
    print("REVISION DE TIPOS NO PLANOS")  # Título
    print("-" * 80)  # Separador

    if columnas_no_planas:  # Si hay columnas no planas
        print(
            "Se detectaron columnas NO compatibles con una salida plana para Tableau:"
        )
        contenido.append(
            "Se detectaron columnas NO compatibles con una salida plana para Tableau:"
        )
        for nombre, dtype_texto in columnas_no_planas:  # Recorre columnas problemáticas
            print(f" - {nombre}: {dtype_texto}")  # Imprime cada una
            contenido.append(f" - {nombre}: {dtype_texto}")  # Guarda cada una
    else:
        print(
            "OK: no se detectaron columnas tipo LIST / STRUCT / ARRAY / OBJECT / MAP."
        )
        contenido.append(
            "OK: no se detectaron columnas tipo LIST / STRUCT / ARRAY / OBJECT / MAP."
        )

    contenido.append("")  # Línea vacía

    columna_tiempo = detectar_columna_tiempo(df.columns)  # Detecta columna temporal

    print("-" * 80)  # Separador
    print("REVISION DE TIEMPO Y CALIDAD")  # Título
    print("-" * 80)  # Separador

    if columna_tiempo is None:  # Si no detecta columna temporal
        print("AVISO: no se detectó una columna temporal automáticamente.")
        contenido.append("AVISO: no se detectó una columna temporal automáticamente.")
    else:
        print(f"Columna temporal detectada: {columna_tiempo}")  # Muestra la columna
        contenido.append(f"Columna temporal detectada: {columna_tiempo}")  # Guarda dato

        duplicados = (
            df.group_by(columna_tiempo)  # Agrupa por tiempo
            .len()  # Cuenta filas por timestamp
            .filter(pl.col("len") > 1)  # Conserva los duplicados
        )

        if duplicados.height > 0:  # Si hay duplicados
            print(f"AVISO: se detectaron {duplicados.height:,} timestamps duplicados.")
            contenido.append(
                f"AVISO: se detectaron {duplicados.height:,} timestamps duplicados."
            )
        else:
            print("OK: no se detectaron timestamps duplicados.")
            contenido.append("OK: no se detectaron timestamps duplicados.")

        min_fecha = df[columna_tiempo].min()  # Fecha mínima
        max_fecha = df[columna_tiempo].max()  # Fecha máxima

        print(f"Fecha mínima: {min_fecha}")  # Imprime fecha mínima
        print(f"Fecha máxima: {max_fecha}")  # Imprime fecha máxima
        contenido.append(f"Fecha mínima: {min_fecha}")  # Guarda fecha mínima
        contenido.append(f"Fecha máxima: {max_fecha}")  # Guarda fecha máxima

    contenido.append("")  # Línea vacía

    columnas_clave = [
        c
        for c in [
            "open_datetime_utc",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "regimen_mercado",
        ]
        if c in df.columns
    ]  # Selecciona columnas clave presentes

    print("-" * 80)  # Separador
    print("REVISION DE NULOS EN COLUMNAS CLAVE")  # Título
    print("-" * 80)  # Separador

    if columnas_clave:  # Si existen columnas clave
        resumen_nulos = df.select(
            [pl.col(c).is_null().sum().alias(c) for c in columnas_clave]
        )  # Cuenta nulos por columna

        print(resumen_nulos)  # Muestra la tabla de nulos
        contenido.append("Nulos por columna clave:")  # Encabezado
        contenido.append(str(resumen_nulos))  # Guarda la tabla
    else:
        print("AVISO: no se encontraron columnas clave para revisar nulos.")
        contenido.append("AVISO: no se encontraron columnas clave para revisar nulos.")

    contenido.append("")  # Línea vacía
    contenido.append("=" * 80)  # Separador final

    RUTA_REPORTE.write_text("\n".join(contenido), encoding="utf-8")  # Guarda reporte

    print("-" * 80)  # Separador
    print(f"Reporte guardado en: {RUTA_REPORTE}")  # Muestra ruta del reporte
    print("VALIDACION TERMINADA")  # Fin del proceso
    print("=" * 80)  # Separador final


if __name__ == "__main__":
    main()  # Ejecuta la validación
