"""Pruebas de los modelos supervisados y de la extracción de reglas."""

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor

from megabus_ml import config, modelos
from megabus_ml import preparacion as prep
from megabus_ml.reglas import extraer_reglas, predecir_con_reglas


class TestModelos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        datos = prep.cargar_limpio()
        cls.entrenamiento, cls.prueba = prep.dividir_temporal(datos)
        cls.x, cls.y = prep.x_y(cls.entrenamiento)
        cls.x_prueba, cls.y_prueba = prep.x_y(cls.prueba)
        cls.optimizado = modelos.arbol(**config.PARAMETROS_ARBOL_DEFECTO).fit(cls.x, cls.y)
        cls.explicativo = modelos.entrenar_arbol_explicativo(cls.entrenamiento)

    def test_arbol_optimizado_supera_la_linea_base(self):
        m = modelos.metricas_clasificacion(self.y_prueba, self.optimizado.predict(self.x_prueba))
        linea_base = (self.y_prueba == self.y.value_counts().idxmax()).mean()
        self.assertGreaterEqual(m["exactitud"], 0.78)
        self.assertGreaterEqual(m["exactitud"], linea_base + 0.25)
        self.assertGreaterEqual(m["f1_macro"], 0.78)
        self.assertGreaterEqual(m["sensibilidad_ALTA"], 0.75)

    def test_solo_predice_las_tres_clases(self):
        self.assertEqual(set(self.optimizado.predict(self.x_prueba)) - set(config.CLASES), set())

    def test_arbol_explicativo_es_pequeno(self):
        arbol = self.explicativo[-1]
        self.assertLessEqual(arbol.get_depth(), config.PROFUNDIDAD_ARBOL_EXPLICATIVO)
        self.assertLessEqual(arbol.get_n_leaves(), 2 ** config.PROFUNDIDAD_ARBOL_EXPLICATIVO)
        self.assertEqual(arbol.criterion, "entropy")

    def test_la_poda_reduce_el_arbol(self):
        sin_poda = modelos.arbol().fit(self.x, self.y)[-1].get_n_leaves()
        self.assertLess(self.optimizado[-1].get_n_leaves(), sin_poda / 5)

    def test_reproducible(self):
        otro = modelos.arbol(**config.PARAMETROS_ARBOL_DEFECTO).fit(self.x, self.y)
        np.testing.assert_array_equal(otro.predict(self.x_prueba), self.optimizado.predict(self.x_prueba))

    def test_reglas_cubren_todo_y_equivalen_al_arbol(self):
        reglas = extraer_reglas(self.explicativo)
        self.assertEqual(sum(r.soporte for r in reglas), len(self.x))
        self.assertEqual(len(reglas), self.explicativo[-1].get_n_leaves())
        muestra = self.x_prueba.sample(2000, random_state=1)
        transformado = pd.DataFrame(self.explicativo[0].transform(muestra),
                                    columns=self.explicativo[0].get_feature_names_out())
        self.assertEqual(predecir_con_reglas(reglas, transformado), list(self.explicativo.predict(muestra)))
        for regla in reglas:
            self.assertRegex(regla.texto(), r"^SI .+ ENTONCES (BAJA|MEDIA|ALTA)")
            self.assertGreater(regla.confianza, 0.33)

    def test_importancias_suman_uno(self):
        importancia = modelos.importancia_por_variable(self.optimizado)
        self.assertAlmostEqual(importancia.sum(), 1.0, places=6)
        self.assertEqual(set(importancia.index), set(config.VARIABLES_MODELO))

    def test_regresion_explica_la_demanda(self):
        x, y = prep.x_y(self.entrenamiento, config.OBJETIVO_REGRESION)
        x_p, y_p = prep.x_y(self.prueba, config.OBJETIVO_REGRESION)
        regresor = modelos.pipeline(DecisionTreeRegressor(min_samples_leaf=10, random_state=0)).fit(x, y)
        self.assertGreaterEqual(r2_score(y_p, regresor.predict(x_p)), 0.85)


if __name__ == "__main__":
    unittest.main()
