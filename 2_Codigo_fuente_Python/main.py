"""
Actividad 3 - Métodos de aprendizaje supervisado
Predicción del nivel de demanda por estación y hora en el Megabús (Pereira - Dosquebradas)
Autor: Jordan Rafael Mosquera Gaviria

Comandos:
    python main.py entrenar                 Flujo completo: limpieza, ID3, árboles, comparación y gráficas
    python main.py predecir -e Cuba -f 2025-06-10 -H 7 [-l 0]
    python main.py id3                      Entropía, ganancia y razón de ganancia de cada atributo
    python main.py reglas                   Reglas SI-ENTONCES del árbol explicativo
    python main.py generar-datos            Vuelve a generar el dataset de muestra (semilla 2025)

Las pruebas automáticas se corren con:  python -m unittest -v
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

os.environ.setdefault("MPLBACKEND", "Agg")  # gráficas a archivo, sin abrir ventanas

import pandas as pd

from megabus_ml import config, evaluacion, generar_datos, id3, modelos
from megabus_ml import preparacion as prep
from megabus_ml.reglas import extraer_reglas, tabla_reglas

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)


def titulo(texto: str) -> None:
    print(f"\n{'=' * 78}\n{texto}\n{'=' * 78}")


def cmd_generar_datos(args) -> None:
    datos = generar_datos.generar(semilla=args.semilla)
    generar_datos.guardar(datos)
    print(f"Dataset generado con semilla {args.semilla}: {len(datos):,} filas -> {config.ARCHIVO_DATASET}")


def cmd_id3(args, entrenamiento: pd.DataFrame | None = None) -> pd.DataFrame:
    if entrenamiento is None:
        entrenamiento, _ = prep.dividir_temporal(prep.cargar_limpio())
    objetivo = config.OBJETIVO_CLASIFICACION
    titulo("ID3 / C4.5 a mano sobre los datos de entrenamiento (marzo-abril)")
    print(f"Entropía de '{objetivo}': H(S) = {id3.entropia(entrenamiento[objetivo]):.4f} bits "
          f"(máximo posible con 3 clases: {1.5850:.4f})")
    tabla = id3.tabla_ganancias(entrenamiento, config.ATRIBUTOS_ID3, objetivo)
    print(tabla.round(4).to_string(index=False))
    print(f"\nID3 escoge en la raíz: '{tabla.iloc[0]['atributo']}' (mayor ganancia).")
    mejor_c45 = tabla.sort_values("razon_ganancia_C45", ascending=False).iloc[0]["atributo"]
    print(f"C4.5 escoge en la raíz: '{mejor_c45}' (mayor razón de ganancia: corrige el sesgo hacia atributos "
          "con muchos valores).")
    return tabla


def cmd_reglas(args) -> None:
    entrenamiento, _ = prep.dividir_temporal(prep.cargar_limpio())
    explicativo = modelos.entrenar_arbol_explicativo(entrenamiento)
    titulo("Reglas del árbol explicativo (4 niveles)")
    for regla in sorted(extraer_reglas(explicativo), key=lambda r: (config.CLASES.index(r.clase), -r.soporte)):
        print(" -", regla.texto())


def cmd_predecir(args) -> int:
    from megabus_ml.predecir import PredictorDemanda, texto_prediccion

    try:
        predictor = PredictorDemanda()
        resultado = predictor.predecir(args.estacion, args.fecha, args.hora, args.lluvia)
    except ValueError as error:
        print(f"Error: {error}")
        return 1
    print(texto_prediccion(resultado))
    return 0


def cmd_entrenar(args) -> None:
    inicio = time.perf_counter()
    config.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    titulo("1. Carga y limpieza de datos")
    crudo = prep.cargar()
    limpio, reporte = prep.limpiar(crudo)
    datos = prep.agregar_variables(limpio)
    print(reporte)
    (config.DIR_RESULTADOS / "reporte_limpieza.txt").write_text(str(reporte) + "\n", encoding="utf-8")

    entrenamiento, prueba = prep.dividir_temporal(datos)
    print(f"\nEntrenamiento (marzo-abril): {len(entrenamiento):,} filas | Prueba (mayo): {len(prueba):,} filas")

    mensual = pd.read_csv(config.ARCHIVO_DEMANDA_MENSUAL)
    evaluacion.fig_demanda_mensual_real(mensual)
    evaluacion.fig_calibracion(datos, mensual)
    evaluacion.fig_perfil_horario(datos)
    evaluacion.fig_estaciones(datos)
    evaluacion.fig_clases(entrenamiento, prueba)

    tabla_id3 = cmd_id3(args, entrenamiento)
    tabla_id3.to_csv(config.DIR_RESULTADOS / "ganancia_informacion_id3.csv", index=False)

    titulo("2. Árbol de decisión explicativo (4 niveles, criterio entropía)")
    explicativo = modelos.entrenar_arbol_explicativo(entrenamiento)
    reglas = extraer_reglas(explicativo)
    x_prueba, y_prueba = prep.x_y(prueba)
    m_exp = modelos.metricas_clasificacion(y_prueba, explicativo.predict(x_prueba))
    print(f"Hojas (= reglas): {len(reglas)} | Exactitud en mayo: {m_exp['exactitud']:.1%}")
    tabla_reglas(reglas).to_csv(config.DIR_RESULTADOS / "reglas_arbol_explicativo.csv", index=False)
    with open(config.DIR_RESULTADOS / "reglas_arbol_explicativo.txt", "w", encoding="utf-8") as archivo:
        for regla in sorted(reglas, key=lambda r: (config.CLASES.index(r.clase), -r.soporte)):
            archivo.write(regla.texto() + "\n")
    evaluacion.fig_arbol(explicativo)

    titulo("3. Búsqueda de hiperparámetros con validación cruzada (5 grupos de semanas)")
    busqueda = modelos.buscar_mejor_arbol(entrenamiento)
    mejores = modelos.parametros_limpios(busqueda)
    print(f"Mejores parámetros: {mejores} | Exactitud media en validación: {busqueda.best_score_:.1%}")
    with open(config.ARCHIVO_MEJORES_PARAMETROS, "w", encoding="utf-8") as archivo:
        json.dump(mejores, archivo, indent=2)
    resultados_cv = pd.DataFrame(busqueda.cv_results_)[
        ["params", "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]
    ].sort_values("rank_test_score")
    resultados_cv.to_csv(config.DIR_RESULTADOS / "busqueda_hiperparametros.csv", index=False)

    curva = modelos.curva_profundidad(entrenamiento)
    curva.to_csv(config.DIR_RESULTADOS / "curva_profundidad.csv", index=False)
    evaluacion.fig_curva_profundidad(curva)

    titulo("4. Comparación de métodos supervisados (validación en marzo-abril, prueba en mayo)")
    comparacion, entrenados = modelos.comparar_clasificadores(entrenamiento, prueba, modelos.clasificadores(mejores))
    columnas = ["modelo", "exactitud_cv", "exactitud_prueba", "f1_macro_prueba", "sensibilidad_ALTA_prueba",
                "segundos_entrenamiento"]
    print(comparacion[columnas].round(3).to_string(index=False))
    comparacion.to_csv(config.DIR_RESULTADOS / "comparacion_clasificadores.csv", index=False)
    evaluacion.fig_comparacion(comparacion)

    optimizado = entrenados["Árbol de decisión optimizado"]
    pred = optimizado.predict(x_prueba)
    metricas = modelos.metricas_clasificacion(y_prueba, pred)
    from sklearn.metrics import classification_report, confusion_matrix

    reporte_txt = classification_report(y_prueba, pred, labels=config.CLASES, digits=3)
    print("\nÁrbol optimizado en mayo:\n" + reporte_txt)
    with open(config.DIR_RESULTADOS / "metricas_arbol_optimizado.json", "w", encoding="utf-8") as archivo:
        json.dump(
            {
                "parametros": mejores,
                "hojas": int(optimizado[-1].get_n_leaves()),
                "profundidad": int(optimizado[-1].get_depth()),
                **{k: round(float(v), 4) for k, v in metricas.items()},
                "matriz_confusion": {
                    "etiquetas": config.CLASES,
                    "valores": confusion_matrix(y_prueba, pred, labels=config.CLASES).tolist(),
                },
                "reporte": classification_report(y_prueba, pred, labels=config.CLASES, output_dict=True),
            },
            archivo,
            indent=2,
            ensure_ascii=False,
        )
    evaluacion.fig_matriz_confusion(y_prueba, pred)
    importancia = modelos.importancia_por_variable(optimizado)
    importancia.to_csv(config.DIR_RESULTADOS / "importancia_variables.csv", header=["importancia"])
    evaluacion.fig_importancia(importancia)

    titulo("5. Complemento: regresión (¿cuántos pasajeros?)")
    regresion, predicciones = modelos.comparar_regresores(entrenamiento, prueba)
    print(regresion.round(3).to_string(index=False))
    regresion.to_csv(config.DIR_RESULTADOS / "comparacion_regresores.csv", index=False)
    mejor_reg = regresion.iloc[0]["modelo"]
    evaluacion.fig_regresion(prueba[config.OBJETIVO_REGRESION].to_numpy(), predicciones[mejor_reg], mejor_reg)

    print(f"\nListo en {time.perf_counter() - inicio:.0f} s. Resultados en: {config.DIR_RESULTADOS}")


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aprendizaje supervisado sobre la demanda del Megabús")
    sub = parser.add_subparsers(dest="comando", required=True)

    p = sub.add_parser("generar-datos", help="Genera el dataset de muestra")
    p.add_argument("--semilla", type=int, default=config.SEMILLA)
    p.set_defaults(func=cmd_generar_datos)

    sub.add_parser("entrenar", help="Flujo completo de entrenamiento y evaluación").set_defaults(func=cmd_entrenar)
    sub.add_parser("id3", help="Ganancia de información y razón de ganancia").set_defaults(func=cmd_id3)
    sub.add_parser("reglas", help="Reglas del árbol explicativo").set_defaults(func=cmd_reglas)

    p = sub.add_parser("predecir", help="Predice el nivel de demanda de una estación")
    p.add_argument("-e", "--estacion", required=True, help="Nombre o código de la estación, p. ej. Cuba")
    p.add_argument("-f", "--fecha", required=True, help="Fecha AAAA-MM-DD")
    p.add_argument("-H", "--hora", required=True, type=int, help="Hora en formato 24 h (5 a 22)")
    p.add_argument("-l", "--lluvia", type=float, default=0.0, help="Lluvia esperada en mm (por defecto 0)")
    p.set_defaults(func=cmd_predecir)
    return parser


def main(argv=None) -> int:
    args = construir_parser().parse_args(argv)
    salida = args.func(args)
    return salida if isinstance(salida, int) else 0


if __name__ == "__main__":
    sys.exit(main())
