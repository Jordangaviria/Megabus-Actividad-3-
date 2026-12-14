"""
Carga, limpieza y preparación de los datos para los modelos.

Pasos:
    1. cargar()          -> lee el CSV con los tipos correctos.
    2. limpiar()         -> quita duplicados, filas sin pasajeros y completa la lluvia faltante.
    3. agregar_variables -> crea franja_horaria y llueve (para el análisis ID3).
    4. dividir_temporal  -> entrenamiento = marzo-abril, prueba = mayo.
    5. preprocesador()   -> convierte texto en columnas numéricas (one-hot) para scikit-learn.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

FRANJAS = [
    ("madrugada", 5, 5),
    ("pico_manana", 6, 8),
    ("manana", 9, 11),
    ("mediodia", 12, 14),
    ("tarde", 15, 16),
    ("pico_tarde", 17, 19),
    ("noche", 20, 22),
]


@dataclass
class ReporteLimpieza:
    filas_iniciales: int
    duplicados_eliminados: int
    filas_sin_pasajeros: int
    lluvia_faltante_completada: int
    filas_finales: int

    def __str__(self) -> str:
        return (
            f"Filas iniciales: {self.filas_iniciales:,}\n"
            f"Duplicados eliminados: {self.duplicados_eliminados}\n"
            f"Filas sin dato de pasajeros (validador caído) eliminadas: {self.filas_sin_pasajeros}\n"
            f"Valores de lluvia faltantes completados con 0 mm: {self.lluvia_faltante_completada}\n"
            f"Filas finales: {self.filas_finales:,}"
        )


def cargar(ruta=config.ARCHIVO_DATASET) -> pd.DataFrame:
    return pd.read_csv(
        ruta,
        dtype={"estacion_id": str, "estacion": str, "nivel_demanda": str},
        encoding="utf-8",
    )


def limpiar(datos: pd.DataFrame) -> tuple[pd.DataFrame, ReporteLimpieza]:
    inicial = len(datos)
    sin_dup = datos.drop_duplicates()
    duplicados = inicial - len(sin_dup)

    sin_pasajeros = int(sin_dup["pasajeros"].isna().sum())
    limpio = sin_dup.dropna(subset=["pasajeros"]).copy()

    faltante = int(limpio["lluvia_mm"].isna().sum())
    # Si la estación meteorológica no reportó, se asume que no llovió: es el caso más frecuente.
    limpio["lluvia_mm"] = limpio["lluvia_mm"].fillna(0.0)

    limpio["pasajeros"] = limpio["pasajeros"].astype(int)
    limpio = limpio.reset_index(drop=True)
    return limpio, ReporteLimpieza(inicial, duplicados, sin_pasajeros, faltante, len(limpio))


def franja_horaria(hora: int) -> str:
    for nombre, desde, hasta in FRANJAS:
        if desde <= hora <= hasta:
            return nombre
    raise ValueError(f"Hora fuera del horario de servicio: {hora}")


def agregar_variables(datos: pd.DataFrame) -> pd.DataFrame:
    datos = datos.copy()
    datos["franja_horaria"] = datos["hora"].map(franja_horaria)
    datos["llueve"] = (datos["lluvia_mm"] >= config.UMBRAL_LLUVIA_MM).map({True: "si", False: "no"})
    return datos


def cargar_limpio(ruta=config.ARCHIVO_DATASET) -> pd.DataFrame:
    """Atajo: cargar + limpiar + agregar variables."""
    datos, _ = limpiar(cargar(ruta))
    return agregar_variables(datos)


def dividir_temporal(datos: pd.DataFrame, fecha_corte: str = config.FECHA_INICIO_PRUEBA):
    """Entrenamiento: antes de la fecha de corte. Prueba: desde la fecha de corte."""
    entrenamiento = datos[datos["fecha"] < fecha_corte].reset_index(drop=True)
    prueba = datos[datos["fecha"] >= fecha_corte].reset_index(drop=True)
    return entrenamiento, prueba


def semana(datos: pd.DataFrame) -> pd.Series:
    """Número de semana ISO: se usa para que la validación cruzada no mezcle días de una misma semana."""
    return pd.to_datetime(datos["fecha"]).dt.isocalendar().week.astype(int)


def preprocesador(escalar: bool = False) -> ColumnTransformer:
    """One-hot para las variables de texto; escala las numéricas si el modelo lo necesita (KNN, regresión)."""
    try:
        codificador = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        codificador = OneHotEncoder(handle_unknown="ignore", sparse=False)
    numericas = StandardScaler() if escalar else "passthrough"
    return ColumnTransformer(
        [("cat", codificador, config.VARIABLES_CATEGORICAS), ("num", numericas, config.VARIABLES_NUMERICAS)],
        verbose_feature_names_out=False,
    )


def x_y(datos: pd.DataFrame, objetivo: str = config.OBJETIVO_CLASIFICACION):
    return datos[config.VARIABLES_MODELO], datos[objetivo]
