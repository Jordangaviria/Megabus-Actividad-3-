"""
Generador del dataset de muestra: pasajeros que ingresan al Megabús por
estación y por hora.

¿Por qué un dataset generado?
    Megabús no publica sus validaciones por estación y hora (son datos del
    sistema de recaudo). Lo que sí es público son totales: pasajeros por mes
    (informe de rendición de cuentas de Megabús S.A.), totales trimestrales
    (DANE, ETUP) y un estudio con datos de tarjetas inteligentes que reporta
    la participación de las estaciones y las horas pico (Jiménez Narváez y
    Soto Mejía, 2016). Con esas cifras reales se calibra una muestra
    simulada, reproducible con una semilla.

Cómo se calcula el valor esperado de cada fila (estación e, día d, hora h):

    mu = T_mes * k_mes * participacion(e) * factor_dia(d) * perfil(h | tipo de día, perfil de e)
         * efecto_lluvia(h) * efecto_viernes(h) * ruido_dia(d) * ruido_estacion_dia(e, d)

    - T_mes: pasajeros reales del mes (Megabús o Megacable, según la estación).
    - k_mes: constante que hace que la suma del mes coincida con el dato real.
    - participacion: Cuba 26,53 %, Dosquebradas 14,54 %, El Viajero 7,83 % (estudio
      de 2015); el 51,10 % restante se reparte entre las demás estaciones.
    - factor_dia: sábado = 77.344 / 94.731 y domingo = 9,31 % de la semana (estudio).
    - perfil: forma de la demanda a lo largo del día (picos 6-8 y 17:30-19:30).

    Luego pasajeros ~ Poisson(mu * G), con G ~ Gamma(25, 1/25): ruido
    multiplicativo con coeficiente de variación de 20 %.

Al final se agregan a propósito algunos defectos típicos de datos reales
(filas duplicadas, horas sin dato de lluvia, horas sin dato de pasajeros)
para que el paso de limpieza tenga sentido.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .calendario import horas_servicio, info_fecha

# ---------------------------------------------------------------------------
# Perfiles horarios: peso relativo de cada hora del día.
#   origen  = estaciones de barrios residenciales (la gente SALE de ahí en la mañana)
#   destino = estaciones del centro (la gente SALE de ahí en la tarde, de regreso)
#   mixto   = promedio de los dos
# ---------------------------------------------------------------------------
_HORAS = list(range(5, 23))
_PERFIL_BASE = {
    ("laboral", "origen"): [4.5, 10.0, 9.5, 6.5, 4.6, 4.0, 4.0, 4.6, 5.0, 4.8, 4.8, 5.4, 7.0, 7.6, 5.8, 3.6, 2.4, 1.4],
    ("laboral", "destino"): [0.6, 2.4, 3.4, 3.5, 3.8, 4.5, 5.0, 6.5, 6.5, 5.5, 5.5, 6.8, 10.5, 12.5, 9.0, 5.0, 3.0, 1.6],
    ("sabado", "origen"): [2.5, 6.5, 7.5, 7.0, 6.0, 5.8, 5.8, 6.0, 6.4, 6.4, 6.4, 6.4, 6.4, 6.0, 5.0, 3.4, 2.2, 1.2],
    ("sabado", "destino"): [0.4, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.0, 8.0, 8.0, 8.0, 8.0, 7.0, 5.0, 3.0, 2.0, 1.0],
    ("domingo_festivo", "origen"): [0.0, 3.0, 4.5, 6.0, 7.5, 8.5, 8.5, 8.5, 8.8, 8.6, 7.6, 6.5, 6.0, 5.5, 4.5, 3.5, 2.0, 0.0],
    ("domingo_festivo", "destino"): [0.0, 1.0, 2.0, 3.0, 4.5, 6.0, 7.0, 8.0, 9.5, 10.8, 10.8, 9.5, 8.0, 6.5, 5.0, 3.5, 2.0, 0.0],
}

PERFIL_POR_ZONA = {
    "occidente": "origen",
    "dosquebradas": "origen",
    "megacable": "origen",
    "sur": "mixto",
    "pericentro": "mixto",
    "centro": "destino",
}

# Peso relativo de las estaciones "comunes" según su zona (supuesto del modelo).
PESO_ZONA = {"centro": 1.6, "pericentro": 1.0, "sur": 1.0, "occidente": 0.9, "dosquebradas": 1.1}

# Del total de movilizaciones del Megacable, parte aborda en cada estación de cable
# (el resto aborda en Parque Olaya, cuyo registro en este dataset es solo el de la troncal).
PARTICIPACION_CABLE = {"villa_santana": 0.35, "tokio": 0.20}

# Probabilidad de que un día tenga lluvia (temporada de lluvias de marzo a mayo).
PROB_DIA_LLUVIOSO = {3: 0.55, 4: 0.70, 5: 0.65}
_PESO_INICIO_LLUVIA = [0.3, 0.3, 0.3, 0.3, 0.4, 0.5, 0.7, 0.9, 1.2, 1.8, 2.2, 2.4, 2.2, 1.8, 1.4, 1.0, 0.7, 0.5]

# Horas pico por tipo de día (en ellas la lluvia AUMENTA el uso del bus: la gente
# deja la moto o no camina; fuera de ellas lo DISMINUYE: se aplazan viajes).
HORAS_PICO = {"laboral": {6, 7, 17, 18}, "sabado": {7, 8, 13, 14, 15, 16, 17}, "domingo_festivo": {13, 14, 15}}
EFECTO_LLUVIA_PICO = 1.15
EFECTO_LLUVIA_VALLE = 0.88
EFECTO_LLUVIA_FUERTE = 0.95  # adicional cuando llueve 8 mm o más en la hora

# Viernes en la tarde: más viajes de salida de fin de semana.
EFECTO_VIERNES_TARDE = 1.08
FACTOR_VACACIONES = {"laboral": 0.86, "sabado": 0.85, "domingo_festivo": 0.95}

FORMA_GAMMA = 25.0  # ruido multiplicativo con CV = 1/sqrt(25) = 20 %


def perfiles_horarios() -> dict[tuple[str, str], dict[int, float]]:
    """Perfiles normalizados (suman 1 en las horas de servicio de ese tipo de día)."""
    perfiles = {}
    for tipo in ("laboral", "sabado", "domingo_festivo"):
        servicio = set(horas_servicio(tipo))
        for perfil in ("origen", "destino"):
            pesos = {h: p for h, p in zip(_HORAS, _PERFIL_BASE[(tipo, perfil)]) if h in servicio}
            total = sum(pesos.values())
            perfiles[(tipo, perfil)] = {h: p / total for h, p in pesos.items()}
        perfiles[(tipo, "mixto")] = {
            h: (perfiles[(tipo, "origen")][h] + perfiles[(tipo, "destino")][h]) / 2 for h in perfiles[(tipo, "origen")]
        }
    return perfiles


def cargar_estaciones() -> pd.DataFrame:
    return pd.read_csv(config.ARCHIVO_ESTACIONES)


def cargar_indicadores_2015() -> dict[str, float]:
    tabla = pd.read_csv(config.ARCHIVO_VALIDACIONES_2015)
    numericos = pd.to_numeric(tabla["valor"], errors="coerce")
    return dict(zip(tabla["indicador"], numericos))


def cargar_totales_mensuales() -> pd.DataFrame:
    return pd.read_csv(config.ARCHIVO_DEMANDA_MENSUAL)


def participaciones(estaciones: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Participación de cada estación en la demanda de su sistema (troncal o cable)."""
    ind = cargar_indicadores_2015()
    fijas = {
        "cuba": ind["pct_intercambiador_cuba"] / 100,
        "dosquebradas": ind["pct_intercambiador_dosquebradas"] / 100,
        "el_viajero": ind["pct_estacion_el_viajero"] / 100,
    }
    resto = estaciones[~estaciones["estacion_id"].isin(fijas) & (estaciones["zona"] != "megacable")]
    # La demanda de una estación común depende de su zona y de cuántas líneas la sirven
    # (más líneas = más frecuencia = más atractiva), con una variación propia de cada estación.
    pesos = (
        resto["zona"].map(PESO_ZONA).to_numpy()
        * (1 + 0.30 * (resto["num_lineas"].to_numpy() - 1))
        * rng.lognormal(0.0, 0.15, len(resto))
    )
    pesos = pesos / pesos.sum() * (ind["pct_otras_37_estaciones"] / 100)
    serie = pd.Series(dict(zip(resto["estacion_id"], pesos)))
    for clave, valor in {**fijas, **PARTICIPACION_CABLE}.items():
        serie[clave] = valor
    return serie


def simular_lluvia(fechas: list[pd.Timestamp], rng: np.random.Generator) -> dict[tuple[str, int], float]:
    """Lluvia (mm) por fecha y hora para toda la ciudad. Solo se guardan las horas con lluvia."""
    pesos_inicio = np.array(_PESO_INICIO_LLUVIA) / sum(_PESO_INICIO_LLUVIA)
    lluvia: dict[tuple[str, int], float] = {}
    for fecha in fechas:
        if rng.random() >= PROB_DIA_LLUVIOSO.get(fecha.month, 0.6):
            continue
        episodios = 1 if rng.random() < 0.8 else 2
        for _ in range(episodios):
            inicio = int(rng.choice(_HORAS, p=pesos_inicio))
            duracion = int(rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))
            for h in range(inicio, min(inicio + duracion, 23)):
                mm = max(0.1, round(float(rng.gamma(1.3, 2.8)), 1))
                clave = (fecha.strftime("%Y-%m-%d"), h)
                lluvia[clave] = round(lluvia.get(clave, 0.0) + mm, 1)
    return lluvia


def nivel_demanda(pasajeros: pd.Series) -> pd.Series:
    """Etiqueta BAJA / MEDIA / ALTA según los umbrales de config.py."""
    nivel = pd.Series(pd.NA, index=pasajeros.index, dtype="object")
    validos = pasajeros.notna()
    p = pasajeros[validos]
    nivel[validos] = np.where(p >= config.UMBRAL_ALTA, "ALTA", np.where(p >= config.UMBRAL_MEDIA, "MEDIA", "BAJA"))
    return nivel


def generar(
    fecha_inicio: str = config.FECHA_INICIO,
    fecha_fin: str = config.FECHA_FIN,
    semilla: int = config.SEMILLA,
    estaciones_ids: list[str] | None = None,
    con_defectos: bool = True,
) -> pd.DataFrame:
    """Genera el dataset. Con la misma semilla siempre se obtienen los mismos datos."""
    rng = np.random.default_rng(semilla)
    estaciones = cargar_estaciones()
    share = participaciones(estaciones, rng)
    perfiles = perfiles_horarios()
    ind = cargar_indicadores_2015()
    factor_tipo = {
        "laboral": 1.0,
        "sabado": ind["validaciones_sabado"] / ind["validaciones_dia_habil_promedio"],
        "domingo_festivo": ind["pct_domingo_semana"] / 100 * ind["validaciones_semana"] / ind["validaciones_dia_habil_promedio"],
    }

    fechas = list(pd.date_range(fecha_inicio, fecha_fin, freq="D"))
    lluvia = simular_lluvia(fechas, rng)

    # 1. Esqueleto: una fila por fecha, hora de servicio y estación.
    filas = []
    for fecha in fechas:
        info = info_fecha(fecha.date())
        ruido_dia = rng.normal(1.0, 0.03)
        for h in horas_servicio(info["tipo_dia"]):
            filas.append({**info, "hora": h, "lluvia_mm": lluvia.get((info["fecha"], h), 0.0), "_ruido_dia": ruido_dia})
    calendario = pd.DataFrame(filas)
    datos = calendario.merge(estaciones, how="cross")

    # 2. Valor esperado sin calibrar.
    perfil_est = datos["zona"].map(PERFIL_POR_ZONA)
    datos["_perfil"] = [perfiles[(t, p)][h] for t, p, h in zip(datos["tipo_dia"], perfil_est, datos["hora"])]
    datos["_share"] = datos["estacion_id"].map(share)
    datos["_factor_dia"] = datos["tipo_dia"].map(factor_tipo)
    datos.loc[datos["vacaciones"] == 1, "_factor_dia"] *= datos.loc[datos["vacaciones"] == 1, "tipo_dia"].map(FACTOR_VACACIONES)

    llueve = datos["lluvia_mm"] >= config.UMBRAL_LLUVIA_MM
    pico = np.array([h in HORAS_PICO[t] for t, h in zip(datos["tipo_dia"], datos["hora"])])
    efecto_lluvia = np.where(llueve & pico, EFECTO_LLUVIA_PICO, np.where(llueve, EFECTO_LLUVIA_VALLE, 1.0))
    efecto_lluvia = efecto_lluvia * np.where(datos["lluvia_mm"] >= 8, EFECTO_LLUVIA_FUERTE, 1.0)
    viernes_tarde = (datos["dia_semana"] == "viernes") & datos["hora"].between(16, 20)
    efecto_viernes = np.where(viernes_tarde, EFECTO_VIERNES_TARDE, 1.0)

    clave_est_dia = datos["estacion_id"] + "|" + datos["fecha"]
    ruido_est_dia = {k: rng.lognormal(0.0, 0.05) for k in clave_est_dia.unique()}
    datos["_mu"] = (
        datos["_share"] * datos["_factor_dia"] * datos["_perfil"] * efecto_lluvia * efecto_viernes
        * datos["_ruido_dia"] * clave_est_dia.map(ruido_est_dia)
    )

    # 3. Calibración: cada mes suma lo que reportó Megabús S.A. (troncal) o el Megacable.
    reales = cargar_totales_mensuales()
    reales = reales[reales["anio"] == 2025].set_index(["sistema", "mes"])["pasajeros"]
    datos["_mes"] = pd.to_datetime(datos["fecha"]).dt.month
    datos["_sistema"] = np.where(datos["zona"] == "megacable", "megacable", "megabus")
    suma_mu = datos.groupby(["_sistema", "_mes"])["_mu"].transform("sum")
    # Fracción del total del sistema que representan las estaciones del dataset:
    # 100 % en la troncal y 55 % en el cable (el resto aborda en Parque Olaya-cable).
    fraccion = {"megabus": 1.0, "megacable": sum(PARTICIPACION_CABLE.values())}
    # La suma se calcula sobre la red completa del mes; si se pidió un rango de días
    # parcial, la escala se ajusta a la fracción del mes representada.
    dias_mes = pd.to_datetime(datos["fecha"]).dt.days_in_month
    dias_incluidos = datos.groupby(["_sistema", "_mes"])["fecha"].transform("nunique")
    total_mes = [reales.get((s, m), np.nan) * fraccion[s] for s, m in zip(datos["_sistema"], datos["_mes"])]
    datos["_mu"] = datos["_mu"] / suma_mu * np.array(total_mes, dtype=float) * dias_incluidos / dias_mes

    # 4. Muestreo: Poisson con ruido Gamma (binomial negativa).
    g = rng.gamma(FORMA_GAMMA, 1.0 / FORMA_GAMMA, len(datos))
    datos["pasajeros"] = rng.poisson(datos["_mu"].to_numpy() * g).astype(float)
    datos["nivel_demanda"] = nivel_demanda(datos["pasajeros"])

    if estaciones_ids is not None:
        datos = datos[datos["estacion_id"].isin(estaciones_ids)]

    columnas = [
        "fecha", "dia_semana", "tipo_dia", "es_festivo", "vacaciones", "hora",
        "estacion_id", "estacion", "tipo_estacion", "zona", "num_lineas", "estacion_principal", "distancia_centro_km",
        "lluvia_mm", "pasajeros", "nivel_demanda",
    ]
    datos = datos[columnas].sort_values(["fecha", "hora", "estacion_id"]).reset_index(drop=True)

    if con_defectos:
        datos = agregar_defectos(datos, rng)
    return datos


def agregar_defectos(datos: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Defectos típicos de un export real, para ejercitar la limpieza."""
    datos = datos.copy()
    # a) Horas en que la estación meteorológica no reportó (toda la ciudad sin dato).
    horas = datos[["fecha", "hora"]].drop_duplicates()
    sin_lluvia = horas.sample(frac=0.012, random_state=int(rng.integers(1_000_000)))
    marca = datos.set_index(["fecha", "hora"]).index.isin(sin_lluvia.set_index(["fecha", "hora"]).index)
    datos.loc[marca, "lluvia_mm"] = np.nan
    # b) Validadores caídos: estación-hora sin conteo de pasajeros.
    caidas = datos.sample(frac=0.0015, random_state=int(rng.integers(1_000_000))).index
    datos.loc[caidas, ["pasajeros", "nivel_demanda"]] = np.nan
    # c) Filas cargadas dos veces.
    dup = datos.sample(n=min(45, len(datos)), random_state=int(rng.integers(1_000_000)))
    datos = pd.concat([datos, dup]).sort_values(["fecha", "hora", "estacion_id"], kind="stable").reset_index(drop=True)
    return datos


def guardar(datos: pd.DataFrame, ruta=config.ARCHIVO_DATASET) -> None:
    datos = datos.copy()
    datos["pasajeros"] = datos["pasajeros"].astype("Int64")
    datos.to_csv(ruta, index=False, encoding="utf-8")


if __name__ == "__main__":
    df = generar()
    guardar(df)
    print(f"Dataset generado: {len(df):,} filas -> {config.ARCHIVO_DATASET}")
