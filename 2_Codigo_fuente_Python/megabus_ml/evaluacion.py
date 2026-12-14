"""
Gráficas y tablas de evaluación. Todas las figuras se guardan en resultados/figuras.

Colores: una sola paleta para todo el proyecto. Las clases BAJA, MEDIA y ALTA
son un orden (de menos a más demanda), por eso van en tonos de un mismo azul,
de claro a oscuro.
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from . import config
from .reglas import Traductor

TEXTO = "#191919"
TEXTO_2 = "#666666"
REJILLA = "#e6e6e6"
SERIE = ["#257de0", "#f47230", "#00b894"]  # azul, naranja, aguamarina
COLOR_CLASE = {"BAJA": "#9dc8f7", "MEDIA": "#338ced", "ALTA": "#0f4a96"}
TEXTO_CLASE = {"BAJA": TEXTO, "MEDIA": TEXTO, "ALTA": "#ffffff"}
AZUL_SECUENCIAL = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": TEXTO,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXTO,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXTO_2,
        "ytick.color": TEXTO_2,
        "legend.frameon": False,
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def _guardar(fig, nombre: str):
    config.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    ruta = config.DIR_FIGURAS / nombre
    fig.savefig(ruta, facecolor="white")
    return ruta


def _rejilla_y(ax):
    ax.yaxis.grid(True, color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)


def _miles(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def fig_demanda_mensual_real(mensual: pd.DataFrame):
    datos = mensual[mensual["sistema"] == "megabus"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for color, (anio, grupo) in zip(SERIE, datos.groupby("anio")):
        ax.plot(grupo["mes"], grupo["pasajeros"] / 1e6, color=color, linewidth=2, marker="o", markersize=5, label=str(anio))
        ultimo = grupo.iloc[-1]
        ax.annotate(str(anio), (ultimo["mes"], ultimo["pasajeros"] / 1e6), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXTO, fontsize=9)
    ax.axvspan(2.6, 5.4, color="#eef3f8", zorder=0)
    ax.text(4, 2.62, "periodo de la muestra\n(mar-may 2025)", ha="center", color=TEXTO_2, fontsize=8)
    ax.set_xticks(range(1, 13), ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"])
    ax.set_ylim(2.5, 3.4)
    ax.set_ylabel("millones de pasajeros")
    ax.set_title("Pasajeros del Megabús por mes (dato real)")
    _rejilla_y(ax)
    fig.text(0, -0.04, "Fuente: Megabús S.A., Informe previo de rendición de cuentas 2025. 2025 llega hasta noviembre.",
             color=TEXTO_2, fontsize=8)
    return fig, _guardar(fig, "01_demanda_mensual_real.png")


def fig_calibracion(datos: pd.DataFrame, mensual: pd.DataFrame):
    troncal = datos[datos["zona"] != "megacable"]
    simulado = troncal.groupby(pd.to_datetime(troncal["fecha"]).dt.month)["pasajeros"].sum()
    real = mensual[(mensual["sistema"] == "megabus") & (mensual["anio"] == 2025)].set_index("mes")["pasajeros"]
    meses = list(simulado.index)
    x = np.arange(len(meses))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(x - 0.2, real.loc[meses] / 1e6, width=0.38, color=SERIE[0], label="Real (Megabús S.A.)")
    ax.bar(x + 0.2, simulado / 1e6, width=0.38, color=SERIE[1], label="Muestra generada")
    for i, mes in enumerate(meses):
        dif = (simulado[mes] - real[mes]) / real[mes] * 100
        ax.text(i, max(simulado[mes], real[mes]) / 1e6 + 0.05, f"dif. {dif:+.2f} %", ha="center", color=TEXTO, fontsize=9)
    ax.set_xticks(x, ["marzo", "abril", "mayo"])
    ax.set_ylim(0, 3.6)
    ax.set_ylabel("millones de pasajeros")
    ax.set_title("La muestra reproduce los totales reales de cada mes")
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.32))
    _rejilla_y(ax)
    return fig, _guardar(fig, "02_calibracion_muestra.png")


def fig_perfil_horario(datos: pd.DataFrame):
    nombres = {"laboral": "Día laboral", "sabado": "Sábado", "domingo_festivo": "Domingo o festivo"}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for color, tipo in zip(SERIE, nombres):
        perfil = datos[datos["tipo_dia"] == tipo].groupby("hora")["pasajeros"].sum()
        dias = datos.loc[datos["tipo_dia"] == tipo, "fecha"].nunique()
        perfil = perfil / dias / 1000
        ax.plot(perfil.index, perfil.values, color=color, linewidth=2, marker="o", markersize=4, label=nombres[tipo])
    ax.axvspan(5.5, 8.5, color="#eef3f8", zorder=0)
    ax.axvspan(16.5, 19.5, color="#eef3f8", zorder=0)
    ax.set_ylim(0, 12.8)
    ax.text(7, 12.2, "pico mañana", ha="center", color=TEXTO_2, fontsize=8)
    ax.text(18, 12.2, "pico tarde", ha="center", color=TEXTO_2, fontsize=8)
    ax.set_xticks(range(5, 23))
    ax.set_xlabel("hora del día")
    ax.set_ylabel("miles de pasajeros por hora")
    ax.set_title("Perfil horario de la demanda (todo el sistema)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.93))
    _rejilla_y(ax)
    return fig, _guardar(fig, "03_perfil_horario.png")


def fig_estaciones(datos: pd.DataFrame, n: int = 15):
    por_dia = datos.groupby(["estacion", "fecha"])["pasajeros"].sum().groupby("estacion").mean()
    top = por_dia.sort_values(ascending=True).tail(n)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.barh(top.index, top.values, color=SERIE[0], height=0.65)
    for y, v in enumerate(top.values):
        ax.text(v + max(top) * 0.01, y, _miles(v), va="center", color=TEXTO, fontsize=8.5)
    ax.set_xlabel("pasajeros por día (promedio)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: _miles(v)))
    ax.set_title(f"Las {n} estaciones con más pasajeros")
    ax.xaxis.grid(True, color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, colors=TEXTO)
    return fig, _guardar(fig, "04_estaciones_mas_demanda.png")


def fig_clases(entrenamiento: pd.DataFrame, prueba: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    grupos = [("Entrenamiento\n(marzo-abril)", entrenamiento), ("Prueba\n(mayo)", prueba)]
    izquierda = np.zeros(len(grupos))
    for clase in config.CLASES:
        valores = np.array([(g["nivel_demanda"] == clase).mean() * 100 for _, g in grupos])
        ax.barh([n for n, _ in grupos], valores, left=izquierda, color=COLOR_CLASE[clase], edgecolor="white",
                linewidth=2, height=0.55, label=clase)
        for i, (v, l) in enumerate(zip(valores, izquierda)):
            ax.text(l + v / 2, i, f"{clase}\n{v:.0f} %", ha="center", va="center", color=TEXTO_CLASE[clase], fontsize=8.5)
        izquierda += valores
    ax.set_xlim(0, 100)
    ax.set_xlabel("% de las horas-estación")
    ax.set_title("Distribución de la variable objetivo (nivel de demanda)")
    ax.tick_params(axis="y", length=0, colors=TEXTO)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.22))
    fig.text(0, -0.2, f"BAJA: menos de {config.UMBRAL_MEDIA} pasajeros/hora · MEDIA: {config.UMBRAL_MEDIA} a "
             f"{config.UMBRAL_ALTA - 1} · ALTA: {config.UMBRAL_ALTA} o más", color=TEXTO_2, fontsize=8)
    return fig, _guardar(fig, "05_distribucion_clases.png")


# ---------------------------------------------------------------------------
# Árbol de decisión
# ---------------------------------------------------------------------------
def _texto_condicion(traductor: Traductor, variable: str, umbral: float) -> str:
    """Condición del lado izquierdo (variable <= umbral), en lenguaje natural."""
    from .reglas import Condicion

    return traductor.simplificar([Condicion(variable, "<=", umbral)])[0]


def fig_arbol(pipeline_arbol, titulo: str = "Árbol de decisión explicativo (4 niveles, criterio: entropía)"):
    """Dibuja el árbol de izquierda a derecha. Rama de arriba = 'sí' cumple la condición; abajo = 'no'."""
    preprocesador, modelo = pipeline_arbol[0], pipeline_arbol[-1]
    t = modelo.tree_
    nombres = list(preprocesador.get_feature_names_out())
    traductor = Traductor(preprocesador)
    clases = list(modelo.classes_)

    posiciones: dict[int, tuple[float, float]] = {}
    contador = [0]

    def ubicar(nodo: int, profundidad: int) -> float:
        izq, der = t.children_left[nodo], t.children_right[nodo]
        if izq == -1:
            y = contador[0]
            contador[0] += 1
        else:
            y = (ubicar(izq, profundidad + 1) + ubicar(der, profundidad + 1)) / 2
        posiciones[nodo] = (profundidad, y)
        return y

    ubicar(0, 0)
    hojas = contador[0]
    profundidad = max(p[0] for p in posiciones.values())
    fig, ax = plt.subplots(figsize=(3.0 * (profundidad + 1), 0.62 * hojas + 1))
    dx = 3.0

    for nodo, (d, y) in posiciones.items():
        izq, der = t.children_left[nodo], t.children_right[nodo]
        x = d * dx
        if izq != -1:
            for hijo, etiqueta in ((izq, "sí"), (der, "no")):
                hx, hy = posiciones[hijo][0] * dx, posiciones[hijo][1]
                ax.plot([x + 1.15, x + 1.5, x + 1.5, hx - 1.15], [y, y, hy, hy], color="#9e9e9e", linewidth=1, zorder=1)
                ax.text(x + 1.58, hy - 0.12, etiqueta, color=TEXTO_2, fontsize=7.5, va="bottom")

    for nodo, (d, y) in posiciones.items():
        x = d * dx
        proporciones = t.value[nodo][0] / t.value[nodo][0].sum()
        n = int(t.n_node_samples[nodo])
        clase = clases[int(np.argmax(proporciones))]
        if t.children_left[nodo] == -1:
            texto = f"{clase}  {proporciones.max():.0%}\nn = {_miles(n)}"
            ax.text(x, y, texto, ha="center", va="center", fontsize=8, color=TEXTO_CLASE[clase], fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor=COLOR_CLASE[clase], edgecolor="white", linewidth=1.5),
                    zorder=3)
        else:
            condicion = _texto_condicion(traductor, nombres[t.feature[nodo]], float(t.threshold[nodo]))
            texto = f"{condicion}\nn = {_miles(n)} · mayoría {clase}"
            ax.text(x, y, texto, ha="center", va="center", fontsize=7.5, color=TEXTO,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#9e9e9e", linewidth=1), zorder=3)

    ax.set_xlim(-1.4, profundidad * dx + 1.4)
    ax.set_ylim(hojas - 0.4, -0.8)
    ax.axis("off")
    ax.set_title(titulo, loc="left")
    return fig, _guardar(fig, "06_arbol_explicativo.png")


def fig_curva_profundidad(curva: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(curva["profundidad"], curva["exactitud_entrenamiento"] * 100, color=SERIE[0], linewidth=2, marker="o",
            markersize=5, label="Entrenamiento")
    ax.plot(curva["profundidad"], curva["exactitud_validacion"] * 100, color=SERIE[1], linewidth=2, marker="o",
            markersize=5, label="Validación cruzada")
    mejor = curva.loc[curva["exactitud_validacion"].idxmax()]
    ax.annotate(f"mejor validación: {mejor['exactitud_validacion']:.1%}\n(profundidad {int(mejor['profundidad'])})",
                (mejor["profundidad"], mejor["exactitud_validacion"] * 100), xytext=(10, -42), textcoords="offset points",
                fontsize=8.5, color=TEXTO, arrowprops=dict(arrowstyle="-", color=TEXTO_2))
    ax.set_xlabel("profundidad máxima del árbol")
    ax.set_ylabel("exactitud (%)")
    ax.set_title("Sobreajuste: más profundidad no siempre es mejor")
    ax.legend(loc="lower right")
    _rejilla_y(ax)
    return fig, _guardar(fig, "07_curva_profundidad.png")


def fig_matriz_confusion(y_real, y_pred, titulo: str = "Matriz de confusión - árbol optimizado (mayo)"):
    matriz = confusion_matrix(y_real, y_pred, labels=config.CLASES)
    porcentaje = matriz / matriz.sum(axis=1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    from matplotlib.colors import LinearSegmentedColormap

    mapa = LinearSegmentedColormap.from_list("azul", AZUL_SECUENCIAL)
    ax.imshow(porcentaje, cmap=mapa, vmin=0, vmax=100)
    for i in range(3):
        for j in range(3):
            color = "white" if porcentaje[i, j] > 55 else TEXTO
            ax.text(j, i, f"{_miles(matriz[i, j])}\n{porcentaje[i, j]:.0f} %", ha="center", va="center", color=color,
                    fontsize=9)
    ax.set_xticks(range(3), config.CLASES)
    ax.set_yticks(range(3), config.CLASES)
    ax.set_xlabel("clase predicha")
    ax.set_ylabel("clase real")
    ax.set_title(titulo, fontsize=11)
    for borde in ax.spines.values():
        borde.set_visible(False)
    ax.tick_params(length=0, colors=TEXTO)
    return fig, _guardar(fig, "08_matriz_confusion.png")


def fig_comparacion(tabla: pd.DataFrame):
    datos = tabla.sort_values("exactitud_prueba", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 3.9))
    colores = [SERIE[1] if "optimizado" in m else SERIE[0] for m in datos["modelo"]]
    ax.barh(datos["modelo"], datos["exactitud_prueba"] * 100, color=colores, height=0.62)
    for y, v in enumerate(datos["exactitud_prueba"] * 100):
        ax.text(v + 0.8, y, f"{v:.1f} %", va="center", color=TEXTO, fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("exactitud en mayo (datos que el modelo no vio)")
    ax.set_title("Comparación de métodos supervisados")
    ax.xaxis.grid(True, color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, colors=TEXTO)
    return fig, _guardar(fig, "09_comparacion_modelos.png")


def fig_importancia(importancia: pd.Series):
    datos = importancia.sort_values(ascending=True)
    etiquetas = {
        "estacion_id": "estación", "tipo_estacion": "tipo de estación", "zona": "zona", "tipo_dia": "tipo de día",
        "dia_semana": "día de la semana", "franja_horaria": "franja horaria", "hora": "hora", "lluvia_mm": "lluvia (mm)",
        "num_lineas": "líneas que la sirven", "estacion_principal": "estación principal", "es_festivo": "festivo",
        "vacaciones": "vacaciones",
    }
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.barh([etiquetas.get(i, i) for i in datos.index], datos.values * 100, color=SERIE[0], height=0.62)
    for y, v in enumerate(datos.values * 100):
        ax.text(v + 0.5, y, f"{v:.1f} %", va="center", color=TEXTO, fontsize=8.5)
    ax.set_xlabel("importancia (% de la reducción total de entropía)")
    ax.set_title("¿Qué variables usa más el árbol optimizado?")
    ax.xaxis.grid(True, color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, colors=TEXTO)
    return fig, _guardar(fig, "10_importancia_variables.png")


def fig_regresion(y_real, y_pred, nombre: str):
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    from matplotlib.colors import LinearSegmentedColormap

    mapa = LinearSegmentedColormap.from_list("azul", AZUL_SECUENCIAL[1:])
    limite = 600
    ax.hexbin(np.clip(y_real, 0, limite), np.clip(y_pred, 0, limite), gridsize=40, cmap=mapa, mincnt=1, bins="log")
    ax.plot([0, limite], [0, limite], color=SERIE[1], linewidth=1.5, label="predicción perfecta")
    ax.set_xlim(0, limite)
    ax.set_ylim(0, limite)
    ax.set_xlabel("pasajeros reales por hora")
    ax.set_ylabel("pasajeros predichos por hora")
    ax.set_title(f"Regresión en mayo: {nombre}", fontsize=11)
    ax.legend(loc="upper left")
    dentro = float(np.mean(np.asarray(y_real) < limite)) * 100
    fig.text(0, -0.03, f"Se muestran las horas con menos de {limite} pasajeros reales ({dentro:.0f} % de los datos); "
             "más oscuro = más horas.", color=TEXTO_2, fontsize=7.5)
    return fig, _guardar(fig, "11_regresion_real_vs_predicho.png")
