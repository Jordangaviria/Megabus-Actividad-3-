"""
Modelos de aprendizaje supervisado.

Clasificación (¿la demanda de la estación en esa hora será BAJA, MEDIA o ALTA?):
    - Árbol de decisión explicativo (4 niveles): pocas reglas que se pueden leer.
    - Árbol de decisión optimizado: hiperparámetros elegidos con validación cruzada
      (poda previa con max_depth y min_samples_leaf, y poda posterior con ccp_alpha).
    - Para comparar: línea base, Naive Bayes, regresión logística, KNN y Random Forest.

Regresión (¿cuántos pasajeros entrarán?): regresión lineal, árbol de regresión y
Random Forest, contra una línea base que siempre responde el promedio.

La validación cruzada agrupa por semana (GroupKFold): así, los días de una misma
semana nunca quedan a la vez en entrenamiento y en validación.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_validate, validation_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from . import config
from . import preparacion as prep

SEMILLA_MODELO = 42
REJILLA_ARBOL = {
    "modelo__max_depth": [8, 12, 16, None],
    "modelo__min_samples_leaf": [1, 10, 30],
    "modelo__ccp_alpha": [0.0, 0.0001, 0.0003],
}
PROFUNDIDADES_CURVA = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30]


def pipeline(modelo, escalar: bool = False) -> Pipeline:
    return Pipeline([("preprocesador", prep.preprocesador(escalar)), ("modelo", modelo)])


def arbol(**parametros) -> Pipeline:
    """Árbol de decisión con criterio de entropía (ganancia de información, como ID3/C4.5)."""
    return pipeline(DecisionTreeClassifier(criterion="entropy", random_state=SEMILLA_MODELO, **parametros))


def validacion_por_semanas(n: int = 5) -> GroupKFold:
    return GroupKFold(n_splits=n)


def entrenar_arbol_explicativo(entrenamiento: pd.DataFrame) -> Pipeline:
    x, y = prep.x_y(entrenamiento)
    return arbol(max_depth=config.PROFUNDIDAD_ARBOL_EXPLICATIVO).fit(x, y)


def buscar_mejor_arbol(entrenamiento: pd.DataFrame, rejilla: dict | None = None) -> GridSearchCV:
    """Prueba todas las combinaciones de la rejilla con validación cruzada de 5 grupos de semanas."""
    x, y = prep.x_y(entrenamiento)
    busqueda = GridSearchCV(
        arbol(),
        rejilla or REJILLA_ARBOL,
        cv=validacion_por_semanas(),
        scoring="accuracy",
        n_jobs=-1,
        return_train_score=True,
    )
    busqueda.fit(x, y, groups=prep.semana(entrenamiento))
    return busqueda


def parametros_limpios(busqueda: GridSearchCV) -> dict:
    """{'modelo__max_depth': 12} -> {'max_depth': 12}."""
    return {k.replace("modelo__", ""): v for k, v in busqueda.best_params_.items()}


def curva_profundidad(entrenamiento: pd.DataFrame, profundidades=None) -> pd.DataFrame:
    """Exactitud en entrenamiento y en validación según la profundidad máxima (muestra el sobreajuste)."""
    profundidades = profundidades or PROFUNDIDADES_CURVA
    x, y = prep.x_y(entrenamiento)
    entreno, valida = validation_curve(
        arbol(),
        x,
        y,
        param_name="modelo__max_depth",
        param_range=profundidades,
        groups=prep.semana(entrenamiento),
        cv=validacion_por_semanas(),
        scoring="accuracy",
        n_jobs=-1,
    )
    return pd.DataFrame(
        {
            "profundidad": profundidades,
            "exactitud_entrenamiento": entreno.mean(axis=1),
            "exactitud_validacion": valida.mean(axis=1),
            "desviacion_validacion": valida.std(axis=1),
        }
    )


def clasificadores(parametros_arbol: dict) -> dict[str, Pipeline]:
    return {
        "Línea base (clase más frecuente)": pipeline(DummyClassifier(strategy="most_frequent")),
        "Naive Bayes gaussiano": pipeline(GaussianNB(), escalar=True),
        "Regresión logística": pipeline(LogisticRegression(max_iter=2000), escalar=True),
        "KNN (k = 15)": pipeline(KNeighborsClassifier(n_neighbors=15), escalar=True),
        "Árbol de decisión explicativo (4 niveles)": arbol(max_depth=config.PROFUNDIDAD_ARBOL_EXPLICATIVO),
        "Árbol de decisión optimizado": arbol(**parametros_arbol),
        "Random Forest (200 árboles)": pipeline(
            RandomForestClassifier(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=SEMILLA_MODELO)
        ),
    }


def metricas_clasificacion(y_real, y_pred) -> dict:
    return {
        "exactitud": accuracy_score(y_real, y_pred),
        "exactitud_balanceada": balanced_accuracy_score(y_real, y_pred),
        "f1_macro": f1_score(y_real, y_pred, average="macro"),
        "sensibilidad_ALTA": recall_score(y_real, y_pred, labels=["ALTA"], average="macro", zero_division=0),
    }


def comparar_clasificadores(
    entrenamiento: pd.DataFrame, prueba: pd.DataFrame, modelos: dict[str, Pipeline]
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Validación cruzada en marzo-abril y evaluación final en mayo para cada modelo."""
    x, y = prep.x_y(entrenamiento)
    x_prueba, y_prueba = prep.x_y(prueba)
    grupos = prep.semana(entrenamiento)
    filas, entrenados = [], {}
    for nombre, modelo in modelos.items():
        cv = cross_validate(modelo, x, y, groups=grupos, cv=validacion_por_semanas(), scoring="accuracy", n_jobs=-1)
        inicio = time.perf_counter()
        modelo.fit(x, y)
        segundos = time.perf_counter() - inicio
        m = metricas_clasificacion(y_prueba, modelo.predict(x_prueba))
        filas.append(
            {
                "modelo": nombre,
                "exactitud_cv": cv["test_score"].mean(),
                "desviacion_cv": cv["test_score"].std(),
                **{f"{k}_prueba": v for k, v in m.items()},
                "segundos_entrenamiento": segundos,
            }
        )
        entrenados[nombre] = modelo
    tabla = pd.DataFrame(filas).sort_values("exactitud_prueba", ascending=False).reset_index(drop=True)
    return tabla, entrenados


def regresores() -> dict[str, Pipeline]:
    return {
        "Línea base (promedio)": pipeline(DummyRegressor(strategy="mean")),
        "Regresión lineal": pipeline(LinearRegression(), escalar=True),
        "Árbol de regresión": pipeline(DecisionTreeRegressor(min_samples_leaf=10, random_state=SEMILLA_MODELO)),
        "Random Forest (150 árboles)": pipeline(
            RandomForestRegressor(n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=SEMILLA_MODELO)
        ),
    }


def comparar_regresores(entrenamiento: pd.DataFrame, prueba: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    x, y = prep.x_y(entrenamiento, config.OBJETIVO_REGRESION)
    x_prueba, y_prueba = prep.x_y(prueba, config.OBJETIVO_REGRESION)
    filas, predicciones = [], {}
    for nombre, modelo in regresores().items():
        modelo.fit(x, y)
        pred = np.clip(modelo.predict(x_prueba), 0, None)
        predicciones[nombre] = pred
        filas.append(
            {
                "modelo": nombre,
                "MAE": mean_absolute_error(y_prueba, pred),
                "RMSE": float(np.sqrt(mean_squared_error(y_prueba, pred))),
                "R2": r2_score(y_prueba, pred),
            }
        )
    return pd.DataFrame(filas).sort_values("MAE").reset_index(drop=True), predicciones


def importancia_por_variable(pipeline_arbol: Pipeline) -> pd.Series:
    """Suma la importancia de las columnas one-hot de cada variable original."""
    nombres = pipeline_arbol[0].get_feature_names_out()
    importancias = pd.Series(pipeline_arbol[-1].feature_importances_, index=nombres)
    origen = {}
    for nombre in nombres:
        for variable in config.VARIABLES_CATEGORICAS:
            if nombre.startswith(variable + "_"):
                origen[nombre] = variable
                break
        else:
            origen[nombre] = nombre
    return importancias.groupby(origen).sum().sort_values(ascending=False)
