"""
Configuración central del proyecto.

Aquí quedan juntas las rutas de los archivos, la semilla aleatoria, el periodo
de los datos, los umbrales que definen las clases de demanda y las variables
que usa el modelo. Si se quiere cambiar algo del experimento, se cambia aquí.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
# RAIZ es la carpeta del código (2_Codigo_fuente_Python). Los datos están en la
# carpeta hermana 1_Fuentes_de_datos; si el proyecto se reorganiza con una
# carpeta "datos" dentro del código (por ejemplo, en un repositorio Git), también sirve.
RAIZ = Path(__file__).resolve().parent.parent
CARPETA_ACTIVIDAD = RAIZ.parent


def _carpeta_datos() -> Path:
    for candidata in (CARPETA_ACTIVIDAD / "1_Fuentes_de_datos", RAIZ / "datos"):
        if (candidata / "estaciones.csv").is_file():
            return candidata
    return CARPETA_ACTIVIDAD / "1_Fuentes_de_datos"


DIR_DATOS = _carpeta_datos()
DIR_REALES = DIR_DATOS / "fuentes_reales"
DIR_RESULTADOS = RAIZ / "resultados"
DIR_FIGURAS = DIR_RESULTADOS / "figuras"

ARCHIVO_ESTACIONES = DIR_DATOS / "estaciones.csv"
ARCHIVO_DATASET = DIR_DATOS / "megabus_demanda_estaciones.csv"
ARCHIVO_DEMANDA_MENSUAL = DIR_REALES / "demanda_mensual_megabus_megacable.csv"
ARCHIVO_DEMANDA_ANUAL = DIR_REALES / "demanda_anual_megabus_megacable.csv"
ARCHIVO_ETUP = DIR_REALES / "etup_dane_megabus_trimestral.csv"
ARCHIVO_VALIDACIONES_2015 = DIR_REALES / "validaciones_tarjeta_2015_resumen.csv"
ARCHIVO_MEJORES_PARAMETROS = DIR_RESULTADOS / "mejores_parametros.json"

# ---------------------------------------------------------------------------
# Experimento
# ---------------------------------------------------------------------------
SEMILLA = 2025

# Periodo de la muestra: tres meses completos de 2025.
FECHA_INICIO = "2025-03-01"
FECHA_FIN = "2025-05-31"

# División temporal: se entrena con marzo y abril y se prueba con mayo,
# como si el modelo tuviera que predecir un mes que nunca ha visto.
FECHA_INICIO_PRUEBA = "2025-05-01"

# ---------------------------------------------------------------------------
# Variable objetivo
# ---------------------------------------------------------------------------
# nivel_demanda se define con los pasajeros que ingresan a la estación en
# una hora. Los umbrales salen de los percentiles 50 (77) y 85 (164) del
# periodo de entrenamiento (marzo-abril), redondeados a múltiplos de 5:
#   BAJA  : menos de UMBRAL_MEDIA pasajeros/hora   (la mitad de las horas)
#   MEDIA : entre UMBRAL_MEDIA y UMBRAL_ALTA
#   ALTA  : UMBRAL_ALTA o más                       (el 15 % más cargado)
UMBRAL_MEDIA = 75
UMBRAL_ALTA = 165
CLASES = ["BAJA", "MEDIA", "ALTA"]

# Se considera que "llueve" desde 0,5 mm en la hora.
UMBRAL_LLUVIA_MM = 0.5

# ---------------------------------------------------------------------------
# Variables del modelo
# ---------------------------------------------------------------------------
OBJETIVO_CLASIFICACION = "nivel_demanda"
OBJETIVO_REGRESION = "pasajeros"

VARIABLES_CATEGORICAS = ["estacion_id", "tipo_estacion", "zona", "tipo_dia", "dia_semana", "franja_horaria"]
VARIABLES_NUMERICAS = [
    "hora",
    "lluvia_mm",
    "num_lineas",
    "estacion_principal",
    "es_festivo",
    "vacaciones",
]
# distancia_centro_km queda en el dataset como dato descriptivo, pero NO entra al
# modelo: en la muestra la distancia no explica la demanda y el árbol la usaba como
# atajo para reconocer a las tres estaciones principales (todas a más de 4,3 km).
VARIABLES_MODELO = VARIABLES_CATEGORICAS + VARIABLES_NUMERICAS

# Atributos discretos para el cálculo manual de ID3 / C4.5 (capítulo 17).
ATRIBUTOS_ID3 = [
    "estacion_id",
    "franja_horaria",
    "tipo_dia",
    "dia_semana",
    "tipo_estacion",
    "estacion_principal",
    "zona",
    "llueve",
    "vacaciones",
]

# Hiperparámetros por defecto del árbol optimizado. "main.py entrenar" los
# recalcula con validación cruzada y los guarda en resultados/mejores_parametros.json.
PARAMETROS_ARBOL_DEFECTO = {"max_depth": None, "min_samples_leaf": 10, "ccp_alpha": 0.0001}

# Profundidad del árbol "explicativo": pocas reglas que una persona pueda leer.
PROFUNDIDAD_ARBOL_EXPLICATIVO = 4
