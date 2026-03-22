from __future__ import annotations  # Permite anotaciones modernas.

from datetime import datetime  # Permite registrar fecha y hora.
from pathlib import Path  # Permite trabajar con rutas del proyecto.
from typing import Iterable  # Permite tipar colecciones simples.

import polars as pl  # Permite leer y transformar tablas.
from openpyxl import Workbook  # Permite crear archivos Excel.


PROYECTO_ROOT = Path(__file__).resolve().parent.parent  # Define la raíz del proyecto.

RUTA_BRONZE = (
    PROYECTO_ROOT
    / "data"
    / "bronze"
    / "spot"
    / "BTCUSDT"
    / "1m"
    / "btcusdt_spot_1m_bronze_2019_2026.parquet"
)  # Define la ruta del parquet Bronze.

CARPETA_SALIDA = (
    PROYECTO_ROOT / "data" / "tableau" / "bronze_1m"
)  # Define carpeta de salida.

CARPETA_LOGS = PROYECTO_ROOT / "logs"  # Define carpeta de logs.

LIMITE_FILAS_EXCEL = 1_000_000  # Define un límite seguro por archivo Excel.


def asegurar_carpeta(ruta: Path) -> None:  # Crea la carpeta si no existe.
    ruta.mkdir(parents=True, exist_ok=True)  # Garantiza estructura de salida.


def convertir_fecha_a_texto(
    df: pl.DataFrame, columnas_fecha: Iterable[str]
) -> pl.DataFrame:  # Convierte fechas a texto legible.
    expresiones: list[pl.Expr] = []  # Guarda expresiones de conversión.

    for columna in columnas_fecha:  # Recorre columnas temporales.
        if columna not in df.columns:  # Omite columnas inexistentes.
            continue  # Sigue con la siguiente columna.

        tipo = str(df.schema[columna]).upper()  # Detecta el tipo real.

        if "DATETIME" in tipo:  # Formatea fecha y hora.
            expresiones.append(
                pl.col(columna).dt.strftime("%Y-%m-%d %H:%M:%S").alias(columna)
            )  # Convierte datetime a texto.
        elif "DATE" in tipo:  # Formatea fecha simple.
            expresiones.append(
                pl.col(columna).dt.strftime("%Y-%m-%d").alias(columna)
            )  # Convierte date a texto.

    if expresiones:  # Solo si hay columnas válidas.
        df = df.with_columns(expresiones)  # Ejecuta conversiones.

    return df  # Devuelve el DataFrame ajustado.


def renombrar_columnas_si_existen(
    df: pl.DataFrame, mapa: dict[str, str]
) -> pl.DataFrame:  # Renombra solo columnas presentes.
    mapa_filtrado = {
        origen: destino for origen, destino in mapa.items() if origen in df.columns
    }  # Evita errores por columnas faltantes.

    if mapa_filtrado:  # Solo renombra si hay coincidencias.
        df = df.rename(mapa_filtrado)  # Aplica nombres finales.

    return df  # Devuelve el DataFrame renombrado.


def cargar_bronze() -> pl.DataFrame:  # Lee Bronze usando solo columnas necesarias.
    if not RUTA_BRONZE.exists():  # Verifica existencia del archivo.
        raise FileNotFoundError(
            f"No existe el archivo Bronze: {RUTA_BRONZE}"
        )  # Lanza error claro.

    columnas_objetivo = [
        "open_datetime_utc",
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_asset_volume",
        "number_of_trades",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
    ]  # Define columnas mínimas necesarias.

    lazy_df = pl.scan_parquet(RUTA_BRONZE)  # Abre el parquet en modo lazy.
    columnas_disponibles = lazy_df.collect_schema().names()  # Lee solo el esquema.

    columnas_presentes = [
        columna for columna in columnas_objetivo if columna in columnas_disponibles
    ]  # Conserva solo columnas existentes.

    df = lazy_df.select(columnas_presentes).collect()  # Carga solo columnas necesarias.

    if (
        "open_datetime_utc" not in df.columns and "open_time" in df.columns
    ):  # Crea fecha si falta.
        df = df.with_columns(
            pl.from_epoch(
                pl.col("open_time").cast(pl.Int64, strict=False),
                time_unit="ms",
            ).alias("open_datetime_utc")
        )  # Convierte epoch en milisegundos a datetime.

    if "open_datetime_utc" not in df.columns:  # Valida la existencia final de la fecha.
        raise ValueError(
            "No existe la columna 'open_datetime_utc' ni fue posible construirla."
        )  # Lanza error si no hay eje temporal.

    columnas_float = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_asset_volume",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
    ]  # Define columnas decimales.

    columnas_int = ["number_of_trades"]  # Define columnas enteras.

    expresiones: list[pl.Expr] = []  # Guarda casteos numéricos.

    for columna in columnas_float:  # Recorre columnas float.
        if columna in df.columns:  # Solo si existe.
            expresiones.append(
                pl.col(columna).cast(pl.Float64, strict=False)
            )  # Convierte a Float64.

    for columna in columnas_int:  # Recorre columnas enteras.
        if columna in df.columns:  # Solo si existe.
            expresiones.append(
                pl.col(columna).cast(pl.Int64, strict=False)
            )  # Convierte a Int64.

    if expresiones:  # Solo si hay columnas a convertir.
        df = df.with_columns(expresiones)  # Aplica casteos.

    return df.sort("open_datetime_utc")  # Devuelve la tabla ordenada.


def enriquecer_bronze(
    df: pl.DataFrame,
) -> pl.DataFrame:  # Crea variables útiles para Tableau.
    expresiones: list[pl.Expr] = []  # Guarda nuevas columnas derivadas.

    if {"high", "low"}.issubset(df.columns):  # Valida columnas para rango absoluto.
        expresiones.append(
            (pl.col("high") - pl.col("low")).alias("rango_absoluto")
        )  # Calcula rango absoluto.

    if {"high", "low", "close"}.issubset(
        df.columns
    ):  # Valida columnas para rango relativo.
        expresiones.append(
            pl.when(pl.col("close").is_not_null() & (pl.col("close") != 0))
            .then(((pl.col("high") - pl.col("low")) / pl.col("close")) * 100)
            .otherwise(None)
            .alias("rango_porcentual")
        )  # Calcula rango porcentual.

    if {"open", "close"}.issubset(df.columns):  # Valida columnas para cuerpo de vela.
        expresiones.append(
            (pl.col("close") - pl.col("open")).abs().alias("cuerpo_absoluto")
        )  # Calcula cuerpo absoluto.

        expresiones.append(
            pl.when(pl.col("open").is_not_null() & (pl.col("open") != 0))
            .then(((pl.col("close") - pl.col("open")).abs() / pl.col("open")) * 100)
            .otherwise(None)
            .alias("cuerpo_porcentual")
        )  # Calcula cuerpo porcentual.

    if "close" in df.columns:  # Valida existencia del cierre.
        expresiones.append(
            ((pl.col("close") / pl.col("close").shift(1)) - 1).alias("retorno_1m")
        )  # Calcula retorno simple.

        expresiones.append(
            pl.when(
                pl.col("close").is_not_null()
                & pl.col("close").shift(1).is_not_null()
                & (pl.col("close") > 0)
                & (pl.col("close").shift(1) > 0)
            )
            .then((pl.col("close") / pl.col("close").shift(1)).log())
            .otherwise(None)
            .alias("log_retorno_1m")
        )  # Calcula retorno logarítmico seguro.

    if expresiones:  # Solo si existen derivadas.
        df = df.with_columns(expresiones)  # Añade columnas derivadas.

    if "log_retorno_1m" in df.columns:  # Valida el retorno logarítmico.
        df = df.with_columns(
            pl.col("log_retorno_1m").abs().alias("abs_log_retorno_1m")
        )  # Calcula retorno absoluto.

        df = df.with_columns(
            pl.col("log_retorno_1m")
            .rolling_std(window_size=60, min_samples=2)
            .alias("volatilidad_rodante_60m")
        )  # Calcula volatilidad rodante.

    df = df.with_columns(
        pl.col("open_datetime_utc").dt.strftime("%Y-%m").alias("periodo_mes")
    )  # Crea periodo mensual.

    df = df.with_columns(
        pl.col("open_datetime_utc").dt.year().alias("año")
    )  # Crea año en español.

    df = df.with_columns(
        pl.col("open_datetime_utc").dt.month().alias("mes")
    )  # Crea mes.

    df = df.with_columns(pl.col("open_datetime_utc").dt.day().alias("dia"))  # Crea día.

    df = df.with_columns(
        pl.col("open_datetime_utc").dt.hour().alias("hora")
    )  # Crea hora.

    return df  # Devuelve el DataFrame enriquecido.


def seleccionar_y_renombrar(
    df: pl.DataFrame,
) -> pl.DataFrame:  # Ordena y renombra columnas finales.
    columnas = [
        "open_datetime_utc",
        "periodo_mes",
        "año",
        "mes",
        "dia",
        "hora",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_asset_volume",
        "number_of_trades",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
        "rango_absoluto",
        "rango_porcentual",
        "cuerpo_absoluto",
        "cuerpo_porcentual",
        "retorno_1m",
        "log_retorno_1m",
        "abs_log_retorno_1m",
        "volatilidad_rodante_60m",
    ]  # Define el orden final.

    columnas_presentes = [
        columna for columna in columnas if columna in df.columns
    ]  # Conserva solo columnas presentes.

    df = df.select(columnas_presentes)  # Selecciona columnas finales.

    mapa = {
        "open_datetime_utc": "fecha_hora_utc",
        "periodo_mes": "periodo_mes",
        "año": "año",
        "mes": "mes",
        "dia": "dia",
        "hora": "hora",
        "open": "apertura",
        "high": "maximo",
        "low": "minimo",
        "close": "cierre",
        "volume": "volumen",
        "quote_asset_volume": "volumen_activo_cotizado",
        "number_of_trades": "numero_transacciones",
        "taker_buy_base_volume": "volumen_compra_taker_base",
        "taker_buy_quote_volume": "volumen_compra_taker_cotizado",
        "rango_absoluto": "rango_absoluto",
        "rango_porcentual": "rango_porcentual",
        "cuerpo_absoluto": "cuerpo_absoluto",
        "cuerpo_porcentual": "cuerpo_porcentual",
        "retorno_1m": "retorno_1m",
        "log_retorno_1m": "log_retorno_1m",
        "abs_log_retorno_1m": "abs_log_retorno_1m",
        "volatilidad_rodante_60m": "volatilidad_rodante_60m",
    }  # Define nombres finales.

    return renombrar_columnas_si_existen(
        df, mapa
    )  # Devuelve la tabla lista para Tableau.


def normalizar_valor_excel(
    valor: object,
) -> object:  # Convierte valores a tipos simples para Excel.
    if isinstance(valor, bytes):  # Detecta bytes.
        return valor.decode("utf-8", errors="replace")  # Convierte bytes a texto.

    if isinstance(valor, (list, dict, set, tuple)):  # Detecta estructuras complejas.
        return str(valor)  # Convierte a texto.

    if valor is not None and not isinstance(valor, (str, int, float, bool, datetime)):
        return str(valor)  # Convierte tipos no soportados a texto.

    return valor  # Devuelve el valor si ya es simple.


def exportar_csv_completo(
    df: pl.DataFrame, ruta_csv: Path, columnas_fecha: Iterable[str]
) -> None:  # Exporta el CSV completo.
    df_csv = convertir_fecha_a_texto(df, columnas_fecha)  # Convierte fechas a texto.
    df_csv.write_csv(ruta_csv)  # Guarda el CSV completo.


def exportar_excel_streaming(
    df: pl.DataFrame,
    ruta_xlsx: Path,
    nombre_hoja: str,
    columnas_fecha: Iterable[str],
) -> None:  # Exporta un Excel en modo streaming sin celdas formateadas una por una.
    df_excel = convertir_fecha_a_texto(df, columnas_fecha)  # Convierte fechas a texto.
    libro = Workbook(write_only=True)  # Crea libro en modo streaming.
    hoja = libro.create_sheet(title=nombre_hoja)  # Crea la hoja principal.

    hoja.append(df_excel.columns)  # Escribe encabezados simples.

    try:  # Protege el guardado del libro.
        for fila in df_excel.iter_rows(named=False):  # Recorre filas del DataFrame.
            fila_limpia = [
                normalizar_valor_excel(valor) for valor in fila
            ]  # Limpia valores.
            hoja.append(fila_limpia)  # Escribe fila simple y rápida.

        libro.save(ruta_xlsx)  # Guarda el Excel final.
    finally:  # Asegura cierre del libro.
        libro.close()  # Libera recursos del archivo.


def exportar_excel_por_anio(
    df: pl.DataFrame,
    carpeta_salida: Path,
    prefijo_archivo: str,
    prefijo_hoja: str,
    columnas_fecha: Iterable[str],
) -> list[Path]:  # Exporta varios Excel, uno por año.
    if "año" not in df.columns:  # Valida existencia del año.
        raise ValueError(
            "No existe la columna 'año' para dividir la exportación a Excel."
        )  # Lanza error claro.

    df_excel = convertir_fecha_a_texto(df, columnas_fecha)  # Convierte fechas a texto.

    años = (
        df_excel.select(pl.col("año").drop_nulls().unique().sort())
        .to_series()
        .to_list()
    )  # Obtiene años únicos ordenados.

    rutas_generadas: list[Path] = []  # Guarda archivos Excel generados.

    for año in años:  # Recorre cada año disponible.
        año_int = int(año)  # Convierte el año a entero.
        df_anual = df_excel.filter(pl.col("año") == año_int)  # Filtra solo un año.
        ruta_xlsx = (
            carpeta_salida / f"{prefijo_archivo}_{año_int}.xlsx"
        )  # Define ruta anual.

        exportar_excel_streaming(
            df=df_anual,
            ruta_xlsx=ruta_xlsx,
            nombre_hoja=f"{prefijo_hoja}_{año_int}",
            columnas_fecha=[],
        )  # Exporta el Excel anual.

        rutas_generadas.append(ruta_xlsx)  # Registra la ruta creada.
        print(
            f"Excel anual generado: {ruta_xlsx} | filas: {df_anual.height:,}"
        )  # Informa avance.

    return rutas_generadas  # Devuelve lista de Excel creados.


def guardar_resumen(
    ruta_txt: Path,
    titulo: str,
    rutas_generadas: list[Path],
    filas: int,
    columnas: int,
) -> None:  # Crea un resumen del proceso.
    lineas: list[str] = []  # Guarda el contenido del resumen.
    lineas.append(titulo)  # Añade el título.
    lineas.append("=" * 80)  # Añade separador.
    lineas.append(
        f'fecha_ejecucion: {datetime.now().isoformat(timespec="seconds")}'
    )  # Registra fecha y hora.
    lineas.append(f"filas_exportadas: {filas:,}")  # Registra filas.
    lineas.append(f"columnas_exportadas: {columnas}")  # Registra columnas.
    lineas.append("archivos_generados:")  # Inicia listado de archivos.

    for ruta in rutas_generadas:  # Recorre cada archivo generado.
        lineas.append(f"- {ruta}")  # Añade la ruta al resumen.

    ruta_txt.write_text(
        "\n".join(lineas), encoding="utf-8"
    )  # Guarda el resumen en texto.


def main() -> None:  # Ejecuta el flujo Bronze completo.
    asegurar_carpeta(CARPETA_SALIDA)  # Garantiza carpeta de salida.
    asegurar_carpeta(CARPETA_LOGS)  # Garantiza carpeta de logs.

    print("=" * 80)  # Imprime separador inicial.
    print("INICIO EXPORTACION BRONZE PARA TABLEAU")  # Informa inicio.
    print("=" * 80)  # Imprime separador inicial.

    df = cargar_bronze()  # Lee Bronze.
    df = enriquecer_bronze(df)  # Crea variables útiles.
    df = seleccionar_y_renombrar(df)  # Ordena y renombra columnas.

    ruta_csv = (
        CARPETA_SALIDA / "tabla_bronze_1m_curada_tableau.csv"
    )  # Define CSV completo.

    exportar_csv_completo(
        df=df,
        ruta_csv=ruta_csv,
        columnas_fecha=["fecha_hora_utc"],
    )  # Exporta CSV completo.

    if df.height <= LIMITE_FILAS_EXCEL:  # Decide si cabe en un solo Excel.
        ruta_xlsx = (
            CARPETA_SALIDA / "tabla_bronze_1m_curada_tableau.xlsx"
        )  # Define ruta de Excel único.

        exportar_excel_streaming(
            df=df,
            ruta_xlsx=ruta_xlsx,
            nombre_hoja="bronze_1m",
            columnas_fecha=["fecha_hora_utc"],
        )  # Exporta un solo Excel.

        rutas_excel = [ruta_xlsx]  # Registra un solo archivo.
    else:  # Si no cabe, divide por año.
        rutas_excel = exportar_excel_por_anio(
            df=df,
            carpeta_salida=CARPETA_SALIDA,
            prefijo_archivo="tabla_bronze_1m_curada_tableau",
            prefijo_hoja="bronze_1m",
            columnas_fecha=["fecha_hora_utc"],
        )  # Exporta Excels por año.

    ruta_resumen = (
        CARPETA_LOGS / "resumen_exportacion_bronze_tableau.txt"
    )  # Define ruta del resumen.

    guardar_resumen(
        ruta_txt=ruta_resumen,
        titulo="EXPORTACION BRONZE CURADA PARA TABLEAU",
        rutas_generadas=[ruta_csv, *rutas_excel],
        filas=df.height,
        columnas=df.width,
    )  # Guarda resumen del proceso.

    print("=" * 80)  # Imprime separador final.
    print("EXPORTACION BRONZE FINALIZADA")  # Informa fin del proceso.
    print(f"filas_exportadas: {df.height:,}")  # Muestra filas exportadas.
    print(f"columnas_exportadas: {df.width}")  # Muestra columnas exportadas.
    print(f"csv_completo: {ruta_csv}")  # Muestra ruta del CSV.
    print(
        f"archivos_excel_generados: {len(rutas_excel)}"
    )  # Muestra cantidad de Excel generados.
    print(f"resumen: {ruta_resumen}")  # Muestra ruta del resumen.
    print("=" * 80)  # Imprime separador final.


if __name__ == "__main__":  # Permite ejecutar el script directamente.
    main()  # Ejecuta la función principal.
