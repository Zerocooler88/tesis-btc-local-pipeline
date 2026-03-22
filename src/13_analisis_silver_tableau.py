from __future__ import annotations  # Permite anotaciones modernas.

from datetime import datetime  # Permite registrar fecha y hora.
from numbers import Real  # Permite detectar números reales.
from pathlib import Path  # Permite manejar rutas del proyecto.
from typing import Iterable  # Permite tipar colecciones simples.

import polars as pl  # Permite leer y transformar tablas.
from openpyxl import Workbook  # Permite crear archivos Excel.
from openpyxl.cell import WriteOnlyCell  # Permite escribir Excel en streaming.
from openpyxl.styles import Font  # Permite aplicar negrita.
from openpyxl.styles import PatternFill  # Permite colorear encabezados.


PROYECTO_ROOT = Path(__file__).resolve().parent.parent  # Define la raíz del proyecto.

RUTA_SILVER = (
    PROYECTO_ROOT
    / "data"
    / "silver"
    / "spot"
    / "BTCUSDT"
    / "1m"
    / "btcusdt_spot_1m_silver_2019_2026.parquet"
)  # Define la ruta del parquet Silver.

CARPETA_SALIDA = (
    PROYECTO_ROOT / "data" / "tableau" / "silver_1m"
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
            continue  # Sigue con la siguiente.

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

    return df  # Devuelve DataFrame ajustado.


def renombrar_columnas_si_existen(
    df: pl.DataFrame, mapa: dict[str, str]
) -> pl.DataFrame:  # Renombra solo columnas presentes.
    mapa_filtrado = {
        origen: destino for origen, destino in mapa.items() if origen in df.columns
    }  # Evita errores por columnas faltantes.

    if mapa_filtrado:  # Solo renombra si hay coincidencias.
        df = df.rename(mapa_filtrado)  # Aplica nombres finales.

    return df  # Devuelve DataFrame renombrado.


def cargar_silver() -> pl.DataFrame:  # Lee Silver usando solo columnas necesarias.
    if not RUTA_SILVER.exists():  # Verifica existencia del archivo.
        raise FileNotFoundError(
            f"No existe el archivo Silver: {RUTA_SILVER}"
        )  # Lanza error claro.

    columnas_objetivo = [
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
        "return_1m",
        "log_return_1m",
        "volatilidad_24h",
        "regimen_mercado",
    ]  # Define columnas mínimas necesarias.

    lazy_df = pl.scan_parquet(RUTA_SILVER)  # Abre el parquet en modo lazy.
    columnas_disponibles = lazy_df.collect_schema().names()  # Lee solo el esquema.

    columnas_presentes = [
        columna for columna in columnas_objetivo if columna in columnas_disponibles
    ]  # Conserva solo columnas existentes.

    df = lazy_df.select(columnas_presentes).collect()  # Carga solo columnas necesarias.

    if "open_datetime_utc" not in df.columns:  # Valida eje temporal.
        raise ValueError(
            "No existe la columna 'open_datetime_utc' en Silver."
        )  # Lanza error claro.

    columnas_float = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_asset_volume",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
        "return_1m",
        "log_return_1m",
        "volatilidad_24h",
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


def enriquecer_silver(
    df: pl.DataFrame,
) -> pl.DataFrame:  # Crea variables útiles para Tableau.
    expresiones: list[pl.Expr] = []  # Guarda nuevas columnas derivadas.

    if {"high", "low"}.issubset(df.columns):  # Valida columnas para rango absoluto.
        expresiones.append(
            (pl.col("high") - pl.col("low")).alias("rango_absoluto")
        )  # Calcula rango absoluto.

    if {"high", "low", "open"}.issubset(
        df.columns
    ):  # Valida columnas para rango relativo.
        expresiones.append(
            pl.when(pl.col("open").is_not_null() & (pl.col("open") != 0))
            .then(((pl.col("high") - pl.col("low")) / pl.col("open")) * 100)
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

    if (
        "return_1m" not in df.columns and "close" in df.columns
    ):  # Crea retorno simple si falta.
        expresiones.append(
            ((pl.col("close") / pl.col("close").shift(1)) - 1).alias("return_1m")
        )  # Calcula retorno simple.

    if (
        "log_return_1m" not in df.columns and "close" in df.columns
    ):  # Crea retorno log si falta.
        expresiones.append(
            pl.when(
                pl.col("close").is_not_null()
                & pl.col("close").shift(1).is_not_null()
                & (pl.col("close") > 0)
                & (pl.col("close").shift(1) > 0)
            )
            .then((pl.col("close") / pl.col("close").shift(1)).log())
            .otherwise(None)
            .alias("log_return_1m")
        )  # Calcula retorno logarítmico seguro.

    if {"volume", "number_of_trades"}.issubset(
        df.columns
    ):  # Valida columnas de actividad.
        expresiones.append(
            pl.when(
                pl.col("number_of_trades").is_not_null()
                & (pl.col("number_of_trades") > 0)
            )
            .then(pl.col("volume") / pl.col("number_of_trades"))
            .otherwise(None)
            .alias("volumen_por_transaccion")
        )  # Calcula volumen por transacción.

    if expresiones:  # Solo si existen derivadas.
        df = df.with_columns(expresiones)  # Añade columnas derivadas.

    if (
        "log_return_1m" in df.columns and "abs_log_retorno_1m" not in df.columns
    ):  # Crea retorno absoluto si falta.
        df = df.with_columns(
            pl.col("log_return_1m").abs().alias("abs_log_retorno_1m")
        )  # Calcula retorno absoluto.

    if (
        "volatilidad_24h" not in df.columns and "log_return_1m" in df.columns
    ):  # Crea volatilidad si falta.
        df = df.with_columns(
            pl.col("log_return_1m")
            .rolling_std(window_size=60 * 24, min_samples=2)
            .alias("volatilidad_24h")
        )  # Calcula volatilidad rodante 24h.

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
        "return_1m",
        "log_return_1m",
        "abs_log_retorno_1m",
        "volatilidad_24h",
        "volumen_por_transaccion",
        "regimen_mercado",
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
        "return_1m": "retorno_1m",
        "log_return_1m": "log_retorno_1m",
        "abs_log_retorno_1m": "abs_log_retorno_1m",
        "volatilidad_24h": "volatilidad_24h",
        "volumen_por_transaccion": "volumen_por_transaccion",
        "regimen_mercado": "regimen_mercado",
    }  # Define nombres finales.

    return renombrar_columnas_si_existen(
        df, mapa
    )  # Devuelve la tabla lista para Tableau.


def crear_fila_encabezado(hoja, encabezados: list[str]):  # Crea encabezado con estilo.
    relleno = PatternFill(
        fill_type="solid",
        start_color="D9EAF7",
        end_color="D9EAF7",
    )  # Define color del encabezado.

    fila = []  # Guarda celdas del encabezado.

    for texto in encabezados:  # Recorre cada encabezado.
        celda = WriteOnlyCell(hoja, value=str(texto))  # Crea celda de encabezado.
        celda.font = Font(bold=True)  # Aplica negrita.
        celda.fill = relleno  # Aplica color suave.
        fila.append(celda)  # Añade la celda a la fila.

    return fila  # Devuelve la fila de encabezado lista.


def crear_fila_datos(
    hoja, valores: tuple[object, ...]
):  # Crea una fila de datos en streaming.
    fila = []  # Guarda celdas de la fila.

    for valor in valores:  # Recorre cada valor de la fila.
        if isinstance(valor, bytes):  # Convierte bytes a texto para evitar errores.
            valor = valor.decode("utf-8", errors="replace")  # Normaliza bytes a texto.

        elif isinstance(
            valor, (list, dict, set, tuple)
        ):  # Convierte estructuras no planas a texto.
            valor = str(valor)  # Evita errores al escribir objetos complejos.

        elif valor is not None and not isinstance(
            valor, (str, int, float, bool, datetime)
        ):  # Convierte objetos no soportados a texto.
            valor = str(valor)  # Normaliza tipos extraños.

        celda = WriteOnlyCell(hoja, value=valor)  # Crea celda write-only.

        if isinstance(valor, Real) and not isinstance(
            valor, bool
        ):  # Detecta números reales.
            celda.number_format = (
                "#,##0.00"  # Usa coma para miles y punto para decimales.
            )

        fila.append(celda)  # Añade la celda a la fila.

    return fila  # Devuelve la fila lista.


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
) -> None:  # Exporta un Excel en modo streaming.
    df_excel = convertir_fecha_a_texto(df, columnas_fecha)  # Convierte fechas a texto.
    libro = Workbook(write_only=True)  # Crea libro en modo streaming.
    hoja = libro.create_sheet(title=nombre_hoja)  # Crea la hoja principal.

    hoja.append(
        crear_fila_encabezado(hoja, df_excel.columns)
    )  # Escribe encabezados con estilo.

    try:  # Protege el guardado del libro.
        for fila in df_excel.iter_rows(named=False):  # Recorre filas del DataFrame.
            hoja.append(crear_fila_datos(hoja, fila))  # Escribe fila en streaming.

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
        )  # Informa avance por año.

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


def main() -> None:  # Ejecuta el flujo Silver completo.
    asegurar_carpeta(CARPETA_SALIDA)  # Garantiza carpeta de salida.
    asegurar_carpeta(CARPETA_LOGS)  # Garantiza carpeta de logs.

    print("=" * 80)  # Imprime separador inicial.
    print("INICIO EXPORTACION SILVER PARA TABLEAU")  # Informa inicio.
    print("=" * 80)  # Imprime separador inicial.

    df = cargar_silver()  # Lee Silver.
    df = enriquecer_silver(df)  # Crea variables útiles.
    df = seleccionar_y_renombrar(df)  # Ordena y renombra columnas.

    ruta_csv = (
        CARPETA_SALIDA / "tabla_silver_1m_curada_tableau.csv"
    )  # Define CSV completo.

    exportar_csv_completo(
        df=df,
        ruta_csv=ruta_csv,
        columnas_fecha=["fecha_hora_utc"],
    )  # Exporta CSV completo.

    if df.height <= LIMITE_FILAS_EXCEL:  # Decide si cabe en un solo Excel.
        ruta_xlsx = (
            CARPETA_SALIDA / "tabla_silver_1m_curada_tableau.xlsx"
        )  # Define ruta de Excel único.

        exportar_excel_streaming(
            df=df,
            ruta_xlsx=ruta_xlsx,
            nombre_hoja="silver_1m",
            columnas_fecha=["fecha_hora_utc"],
        )  # Exporta un solo Excel.

        rutas_excel = [ruta_xlsx]  # Registra un solo archivo.
    else:  # Si no cabe, divide por año.
        rutas_excel = exportar_excel_por_anio(
            df=df,
            carpeta_salida=CARPETA_SALIDA,
            prefijo_archivo="tabla_silver_1m_curada_tableau",
            prefijo_hoja="silver_1m",
            columnas_fecha=["fecha_hora_utc"],
        )  # Exporta Excels por año.

    ruta_resumen = (
        CARPETA_LOGS / "resumen_exportacion_silver_tableau.txt"
    )  # Define ruta del resumen.

    guardar_resumen(
        ruta_txt=ruta_resumen,
        titulo="EXPORTACION SILVER CURADA PARA TABLEAU",
        rutas_generadas=[ruta_csv, *rutas_excel],
        filas=df.height,
        columnas=df.width,
    )  # Guarda resumen del proceso.

    print("=" * 80)  # Imprime separador final.
    print("EXPORTACION SILVER FINALIZADA")  # Informa fin del proceso.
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
