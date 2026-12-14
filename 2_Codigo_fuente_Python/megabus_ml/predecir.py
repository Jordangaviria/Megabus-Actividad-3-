"""
Componente de predicción: dada una estación, una fecha, una hora y la lluvia
esperada, dice el nivel de demanda (BAJA / MEDIA / ALTA), cuántos pasajeros se
esperan y por qué: el camino que recorrió el árbol de decisión, escrito como
una regla SI ... ENTONCES ....

Uso:
    from megabus_ml.predecir import PredictorDemanda
    p = PredictorDemanda()
    p.predecir("Cuba", "2025-06-10", 7, lluvia_mm=0)
"""

from __future__ import annotations

import difflib
import json
import unicodedata

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from . import config, modelos
from . import preparacion as prep
from .calendario import a_fecha, horas_servicio, info_fecha
from .reglas import extraer_reglas, regla_de


def normalizar(texto: str) -> str:
    """Minúsculas, sin tildes ni guiones bajos: 'Intercambiador_Cuba' -> 'intercambiador cuba'."""
    texto = unicodedata.normalize("NFD", str(texto).strip().lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return " ".join(texto.replace("_", " ").split())


def parametros_guardados() -> dict:
    """Hiperparámetros elegidos por la última corrida de 'main.py entrenar' (o los de config.py)."""
    try:
        with open(config.ARCHIVO_MEJORES_PARAMETROS, encoding="utf-8") as archivo:
            return json.load(archivo)
    except (OSError, ValueError):
        return dict(config.PARAMETROS_ARBOL_DEFECTO)


class PredictorDemanda:
    def __init__(self, datos: pd.DataFrame | None = None, parametros: dict | None = None):
        datos = prep.cargar_limpio() if datos is None else datos
        self.estaciones = pd.read_csv(config.ARCHIVO_ESTACIONES)
        x, y = prep.x_y(datos)
        self.arbol = modelos.arbol(**(parametros or parametros_guardados())).fit(x, y)
        self.reglas = extraer_reglas(self.arbol, self.estaciones)
        self.regresor = modelos.pipeline(DecisionTreeRegressor(min_samples_leaf=10, random_state=modelos.SEMILLA_MODELO))
        self.regresor.fit(x, datos[config.OBJETIVO_REGRESION])
        self._indice = {}
        for _, fila in self.estaciones.iterrows():
            for clave in (fila["estacion_id"], fila["estacion"], fila["estacion"].replace("Intercambiador ", "")):
                self._indice[normalizar(clave)] = fila["estacion_id"]

    def buscar_estacion(self, texto: str) -> pd.Series:
        clave = normalizar(texto)
        if clave in self._indice:
            return self.estaciones.set_index("estacion_id").loc[self._indice[clave]]
        parecidas = difflib.get_close_matches(clave, list(self._indice), n=6, cutoff=0.6)
        nombres = list(dict.fromkeys(
            self.estaciones.set_index("estacion_id").loc[self._indice[p], "estacion"] for p in parecidas
        ))[:3]
        sugerencia = f" ¿Quiso decir: {', '.join(nombres)}?" if nombres else ""
        raise ValueError(f"Estación no encontrada: '{texto}'.{sugerencia}")

    def fila_modelo(self, estacion: str, fecha, hora: int, lluvia_mm: float = 0.0) -> pd.DataFrame:
        est = self.buscar_estacion(estacion)
        info = info_fecha(a_fecha(fecha))
        try:
            hora = int(hora)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Hora inválida: '{hora}'. Use un número entero entre 0 y 23.") from error
        servicio = horas_servicio(info["tipo_dia"])
        if hora not in servicio:
            raise ValueError(
                f"Hora fuera del horario de servicio: {hora}:00. Un día tipo '{info['tipo_dia']}' "
                f"el sistema opera de {servicio.start}:00 a {servicio.stop - 1}:59."
            )
        lluvia_mm = float(lluvia_mm)
        if lluvia_mm < 0 or np.isnan(lluvia_mm):
            raise ValueError("La lluvia no puede ser negativa.")
        fila = {
            **info,
            "hora": hora,
            "estacion_id": est.name,
            "estacion": est["estacion"],
            "tipo_estacion": est["tipo_estacion"],
            "zona": est["zona"],
            "num_lineas": int(est["num_lineas"]),
            "estacion_principal": int(est["estacion_principal"]),
            "distancia_centro_km": float(est["distancia_centro_km"]),
            "lluvia_mm": lluvia_mm,
        }
        return prep.agregar_variables(pd.DataFrame([fila]))

    def predecir(self, estacion: str, fecha, hora: int, lluvia_mm: float = 0.0) -> dict:
        fila = self.fila_modelo(estacion, fecha, hora, lluvia_mm)
        x = fila[config.VARIABLES_MODELO]
        probabilidades = dict(zip(self.arbol.classes_, self.arbol.predict_proba(x)[0]))
        regla = regla_de(self.arbol, self.reglas, x)[0]
        f = fila.iloc[0]
        return {
            "estacion": f["estacion"],
            "fecha": f["fecha"],
            "dia_semana": f["dia_semana"],
            "tipo_dia": f["tipo_dia"],
            "es_festivo": bool(f["es_festivo"]),
            "vacaciones": bool(f["vacaciones"]),
            "hora": int(f["hora"]),
            "lluvia_mm": float(f["lluvia_mm"]),
            "nivel": str(self.arbol.predict(x)[0]),
            "probabilidades": {c: round(float(probabilidades.get(c, 0.0)), 3) for c in config.CLASES},
            "pasajeros_estimados": int(round(float(self.regresor.predict(x)[0]))),
            "regla": regla.texto(),
            "clase_regla": regla.clase,
        }


DIAS_LEGIBLES = {"miercoles": "miércoles", "sabado": "sábado"}


def texto_prediccion(r: dict) -> str:
    dia = f"{DIAS_LEGIBLES.get(r['dia_semana'], r['dia_semana'])} {r['fecha']}"
    dia += " (festivo)" if r["es_festivo"] else ""
    if r["vacaciones"]:
        dia += " (Semana Santa)"
    probs = " · ".join(f"{c} {p:.0%}" for c, p in r["probabilidades"].items())
    return (
        f"Estación: {r['estacion']}\n"
        f"Fecha:    {dia}, {r['hora']}:00 h, lluvia {r['lluvia_mm']:.1f} mm\n"
        f"Nivel de demanda predicho: {r['nivel']}   ({probs})\n"
        f"Pasajeros estimados en esa hora: {r['pasajeros_estimados']}\n"
        f"Por qué (camino que recorrió el árbol de decisión):\n  {r['regla']}"
    )
