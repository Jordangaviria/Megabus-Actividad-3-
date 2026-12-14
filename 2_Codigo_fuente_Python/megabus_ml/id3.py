"""
ID3 y C4.5 implementados a mano (capítulo 17 de Palma Méndez, 2008).

    Entropía:            H(S) = - sum p_i * log2(p_i)
    Ganancia (ID3):      G(S, A) = H(S) - sum |S_v|/|S| * H(S_v)
    Información de división: SI(S, A) = - sum |S_v|/|S| * log2(|S_v|/|S|)
    Razón de ganancia (C4.5): GR(S, A) = G(S, A) / SI(S, A)

ID3 escoge en cada nodo el atributo con mayor ganancia. Esa medida favorece a
los atributos con muchos valores (por ejemplo, la estación, con 39 valores);
C4.5 corrige ese sesgo dividiendo por la información de división.

Este módulo sirve para entender el algoritmo y comprobarlo con el ejemplo
clásico de "jugar tenis"; el modelo de producción usa scikit-learn.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd


def entropia(etiquetas) -> float:
    conteo = Counter(etiquetas)
    total = sum(conteo.values())
    if total == 0:
        return 0.0
    return -sum((n / total) * math.log2(n / total) for n in conteo.values() if n > 0)


def ganancia_informacion(datos: pd.DataFrame, atributo: str, objetivo: str) -> float:
    total = len(datos)
    resto = sum(len(grupo) / total * entropia(grupo[objetivo]) for _, grupo in datos.groupby(atributo, observed=True))
    return entropia(datos[objetivo]) - resto


def informacion_division(datos: pd.DataFrame, atributo: str) -> float:
    return entropia(datos[atributo])


def razon_ganancia(datos: pd.DataFrame, atributo: str, objetivo: str) -> float:
    division = informacion_division(datos, atributo)
    return 0.0 if division == 0 else ganancia_informacion(datos, atributo, objetivo) / division


def tabla_ganancias(datos: pd.DataFrame, atributos: list[str], objetivo: str) -> pd.DataFrame:
    """Tabla con la ganancia (ID3) y la razón de ganancia (C4.5) de cada atributo."""
    filas = [
        {
            "atributo": a,
            "valores_distintos": datos[a].nunique(),
            "ganancia_ID3": ganancia_informacion(datos, a, objetivo),
            "info_division": informacion_division(datos, a),
            "razon_ganancia_C45": razon_ganancia(datos, a, objetivo),
        }
        for a in atributos
    ]
    tabla = pd.DataFrame(filas).sort_values("ganancia_ID3", ascending=False).reset_index(drop=True)
    tabla["rango_ID3"] = range(1, len(tabla) + 1)
    tabla["rango_C45"] = tabla["razon_ganancia_C45"].rank(ascending=False, method="min").astype(int)
    return tabla


@dataclass
class Nodo:
    """Nodo de un árbol ID3. Si `atributo` es None, es una hoja."""

    clase: str
    n: int
    distribucion: dict
    atributo: str | None = None
    hijos: dict = field(default_factory=dict)

    @property
    def es_hoja(self) -> bool:
        return self.atributo is None


def construir_arbol(
    datos: pd.DataFrame,
    atributos: list[str],
    objetivo: str,
    criterio: str = "ganancia",
    profundidad_max: int | None = None,
    min_muestras: int = 2,
    _profundidad: int = 0,
) -> Nodo:
    """ID3 recursivo (criterio='ganancia') o con la razón de ganancia de C4.5 (criterio='razon')."""
    distribucion = dict(Counter(datos[objetivo]))
    # En caso de empate gana la clase que va primero en orden alfabético (resultado reproducible).
    clase = sorted(distribucion.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    nodo = Nodo(clase=clase, n=len(datos), distribucion=distribucion)

    puro = len(distribucion) == 1
    limite = profundidad_max is not None and _profundidad >= profundidad_max
    if puro or not atributos or limite or len(datos) < min_muestras:
        return nodo

    medida = ganancia_informacion if criterio == "ganancia" else razon_ganancia
    puntajes = {a: medida(datos, a, objetivo) for a in atributos}
    mejor = max(puntajes, key=lambda a: (puntajes[a], -atributos.index(a)))
    if puntajes[mejor] <= 0:
        return nodo

    nodo.atributo = mejor
    restantes = [a for a in atributos if a != mejor]
    for valor, grupo in datos.groupby(mejor, observed=True):
        nodo.hijos[valor] = construir_arbol(
            grupo, restantes, objetivo, criterio, profundidad_max, min_muestras, _profundidad + 1
        )
    return nodo


def predecir(nodo: Nodo, ejemplo: dict) -> str:
    while not nodo.es_hoja:
        valor = ejemplo.get(nodo.atributo)
        if valor not in nodo.hijos:  # valor nunca visto: se responde la clase mayoritaria del nodo
            return nodo.clase
        nodo = nodo.hijos[valor]
    return nodo.clase


def reglas(nodo: Nodo, condiciones: tuple = ()) -> list[dict]:
    """Convierte el árbol en reglas SI ... ENTONCES ... (un camino raíz-hoja = una regla)."""
    if nodo.es_hoja:
        confianza = nodo.distribucion[nodo.clase] / nodo.n
        return [{"condiciones": list(condiciones), "clase": nodo.clase, "soporte": nodo.n, "confianza": confianza}]
    salida = []
    for valor, hijo in nodo.hijos.items():
        salida.extend(reglas(hijo, condiciones + (f"{nodo.atributo} = {valor}",)))
    return salida


def texto_regla(regla: dict) -> str:
    si = " Y ".join(regla["condiciones"]) if regla["condiciones"] else "(siempre)"
    return f"SI {si} ENTONCES {regla['clase']}  [soporte={regla['soporte']}, confianza={regla['confianza']:.0%}]"


def ejemplo_jugar_tenis() -> pd.DataFrame:
    """Los 14 ejemplos clásicos de Quinlan (1986), usados para verificar la implementación."""
    filas = [
        ("soleado", "alta", "alta", "debil", "no"),
        ("soleado", "alta", "alta", "fuerte", "no"),
        ("nublado", "alta", "alta", "debil", "si"),
        ("lluvioso", "media", "alta", "debil", "si"),
        ("lluvioso", "baja", "normal", "debil", "si"),
        ("lluvioso", "baja", "normal", "fuerte", "no"),
        ("nublado", "baja", "normal", "fuerte", "si"),
        ("soleado", "media", "alta", "debil", "no"),
        ("soleado", "baja", "normal", "debil", "si"),
        ("lluvioso", "media", "normal", "debil", "si"),
        ("soleado", "media", "normal", "fuerte", "si"),
        ("nublado", "media", "alta", "fuerte", "si"),
        ("nublado", "alta", "normal", "debil", "si"),
        ("lluvioso", "media", "alta", "fuerte", "no"),
    ]
    return pd.DataFrame(filas, columns=["cielo", "temperatura", "humedad", "viento", "jugar"])
