"""
De árbol a reglas de decisión (capítulo 17: cada camino de la raíz a una hoja
es una regla SI ... ENTONCES ...).

scikit-learn guarda el árbol en arreglos (tree_.feature, tree_.threshold,
children_left, children_right). Aquí se recorre esa estructura, se arma una
regla por hoja y se traduce a lenguaje natural: "estacion_id_cuba > 0.5" se
convierte en "estación = Intercambiador Cuba", "hora <= 8.5" en "hora ≤ 8".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config

ETIQUETAS = {
    "estacion_id": "estación",
    "tipo_estacion": "tipo de estación",
    "zona": "zona",
    "tipo_dia": "tipo de día",
    "dia_semana": "día",
    "franja_horaria": "franja",
    "hora": "hora",
    "lluvia_mm": "lluvia (mm)",
    "num_lineas": "líneas que la sirven",
    "estacion_principal": "estación principal",
    "distancia_centro_km": "distancia al centro (km)",
    "es_festivo": "festivo",
    "vacaciones": "vacaciones",
}
# Cómo se muestran algunos valores (en los datos van sin tildes ni espacios).
VALORES_LEGIBLES = {
    "tipo_dia": {"laboral": "laboral", "sabado": "sábado", "domingo_festivo": "domingo o festivo"},
    "dia_semana": {"miercoles": "miércoles", "sabado": "sábado"},
    "franja_horaria": {
        "madrugada": "madrugada", "pico_manana": "pico de la mañana", "manana": "mañana",
        "mediodia": "mediodía", "tarde": "tarde", "pico_tarde": "pico de la tarde", "noche": "noche",
    },
    "tipo_estacion": {"estacion_cable": "estación de cable"},
}
ENTERAS = {"hora", "num_lineas"}
# Texto para las variables 0/1: (cuando vale 1, cuando vale 0).
BINARIAS = {
    "es_festivo": ("es festivo", "no es festivo"),
    "vacaciones": ("en vacaciones (Semana Santa)", "fuera de vacaciones"),
    "estacion_principal": ("es estación principal", "no es estación principal"),
}


@dataclass
class Condicion:
    variable: str  # columna después del one-hot, p. ej. "estacion_id_cuba" o "hora"
    operador: str  # "<=" o ">"
    umbral: float

    def cumple(self, valor: float) -> bool:
        return valor <= self.umbral if self.operador == "<=" else valor > self.umbral


@dataclass
class Regla:
    hoja: int
    condiciones: list[Condicion]
    clase: str
    soporte: int
    confianza: float
    distribucion: dict = field(default_factory=dict)
    texto_condiciones: list[str] = field(default_factory=list)

    def texto(self) -> str:
        si = " Y ".join(self.texto_condiciones) if self.texto_condiciones else "(siempre)"
        soporte = f"{self.soporte:,}".replace(",", ".")
        return f"SI {si} ENTONCES {self.clase}  [soporte: {soporte} horas-estación, confianza: {self.confianza:.0%}]"


class Traductor:
    """Convierte nombres de columnas one-hot y umbrales en texto legible."""

    def __init__(self, preprocesador, estaciones: pd.DataFrame | None = None):
        self.mapa_onehot: dict[str, tuple[str, str]] = {}
        codificador = preprocesador.named_transformers_["cat"]
        for columna, categorias in zip(config.VARIABLES_CATEGORICAS, codificador.categories_):
            for categoria in categorias:
                self.mapa_onehot[f"{columna}_{categoria}"] = (columna, str(categoria))
        if estaciones is None:
            estaciones = pd.read_csv(config.ARCHIVO_ESTACIONES)
        self.nombre_estacion = dict(zip(estaciones["estacion_id"], estaciones["estacion"]))

    def valor(self, columna: str, categoria: str) -> str:
        if columna == "estacion_id":
            return self.nombre_estacion.get(categoria, categoria)
        return VALORES_LEGIBLES.get(columna, {}).get(categoria, categoria.replace("_", " "))

    def simplificar(self, condiciones: list[Condicion]) -> list[str]:
        """Junta las condiciones de una misma variable (p. ej. hora > 5 y hora ≤ 8 -> 6 ≤ hora ≤ 8)."""
        iguales: dict[str, str] = {}
        distintos: dict[str, list[str]] = {}
        minimo: dict[str, float] = {}
        maximo: dict[str, float] = {}
        orden: list[str] = []

        for c in condiciones:
            if c.variable in self.mapa_onehot:
                columna, categoria = self.mapa_onehot[c.variable]
                if columna not in orden:
                    orden.append(columna)
                if c.operador == ">":
                    iguales[columna] = categoria
                else:
                    distintos.setdefault(columna, []).append(categoria)
            else:
                if c.variable not in orden:
                    orden.append(c.variable)
                if c.operador == ">":
                    minimo[c.variable] = max(minimo.get(c.variable, -math.inf), c.umbral)
                else:
                    maximo[c.variable] = min(maximo.get(c.variable, math.inf), c.umbral)

        textos = []
        for var in orden:
            etiqueta = ETIQUETAS.get(var, var)
            if var in iguales:
                textos.append(f"{etiqueta} = {self.valor(var, iguales[var])}")
            elif var in distintos:
                valores = [self.valor(var, v) for v in distintos[var]]
                if len(valores) == 1:
                    textos.append(f"{etiqueta} ≠ {valores[0]}")
                else:
                    textos.append(f"{etiqueta} no es {{{', '.join(valores)}}}")
            elif var in BINARIAS:
                vale_uno = var in minimo  # > 0.5  ->  vale 1
                textos.append(BINARIAS[var][0] if vale_uno else BINARIAS[var][1])
            else:
                textos.append(self._rango(var, etiqueta, minimo.get(var), maximo.get(var)))
        return textos

    @staticmethod
    def _rango(var: str, etiqueta: str, bajo: float | None, alto: float | None) -> str:
        if var in ENTERAS:
            desde = math.floor(bajo) + 1 if bajo is not None else None
            hasta = math.floor(alto) if alto is not None else None
            if desde is not None and hasta is not None:
                return f"{desde} ≤ {etiqueta} ≤ {hasta}" if desde != hasta else f"{etiqueta} = {desde}"
            return f"{etiqueta} ≥ {desde}" if desde is not None else f"{etiqueta} ≤ {hasta}"
        partes = []
        if bajo is not None:
            partes.append(f"{etiqueta} > {bajo:.2f}")
        if alto is not None:
            partes.append(f"{etiqueta} ≤ {alto:.2f}")
        return " y ".join(partes)


def extraer_reglas(pipeline, estaciones: pd.DataFrame | None = None) -> list[Regla]:
    """Una regla por hoja del árbol del pipeline (pasos: preprocesador + árbol)."""
    preprocesador, arbol = pipeline[0], pipeline[-1]
    nombres = list(preprocesador.get_feature_names_out())
    traductor = Traductor(preprocesador, estaciones)
    t = arbol.tree_
    clases = list(arbol.classes_)
    reglas: list[Regla] = []

    def recorrer(nodo: int, condiciones: list[Condicion]) -> None:
        izquierda, derecha = t.children_left[nodo], t.children_right[nodo]
        if izquierda == -1:  # hoja
            proporciones = t.value[nodo][0] / t.value[nodo][0].sum()
            n = int(t.n_node_samples[nodo])
            indice = int(np.argmax(proporciones))
            reglas.append(
                Regla(
                    hoja=nodo,
                    condiciones=list(condiciones),
                    clase=clases[indice],
                    soporte=n,
                    confianza=float(proporciones[indice]),
                    distribucion={c: round(float(p) * n) for c, p in zip(clases, proporciones)},
                    texto_condiciones=traductor.simplificar(condiciones),
                )
            )
            return
        variable, umbral = nombres[t.feature[nodo]], float(t.threshold[nodo])
        recorrer(izquierda, condiciones + [Condicion(variable, "<=", umbral)])
        recorrer(derecha, condiciones + [Condicion(variable, ">", umbral)])

    recorrer(0, [])
    return reglas


def predecir_con_reglas(reglas: list[Regla], x_transformado: pd.DataFrame) -> list[str]:
    """Clasifica aplicando las reglas una por una (debe coincidir con el árbol)."""
    salida = []
    for _, fila in x_transformado.iterrows():
        for regla in reglas:
            if all(c.cumple(fila[c.variable]) for c in regla.condiciones):
                salida.append(regla.clase)
                break
        else:  # no debería pasar: las reglas de un árbol cubren todos los casos
            salida.append(None)
    return salida


def regla_de(pipeline, reglas: list[Regla], x: pd.DataFrame) -> list[Regla]:
    """Regla (hoja) que el árbol usó para cada fila de x."""
    hojas = pipeline[-1].apply(pipeline[0].transform(x))
    por_hoja = {r.hoja: r for r in reglas}
    return [por_hoja[h] for h in hojas]


def tabla_reglas(reglas: list[Regla]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "clase": r.clase,
                "regla": " Y ".join(r.texto_condiciones),
                "soporte": r.soporte,
                "confianza": round(r.confianza, 3),
                "hoja": r.hoja,
            }
            for r in reglas
        ]
    ).sort_values(["clase", "soporte"], ascending=[True, False]).reset_index(drop=True)
