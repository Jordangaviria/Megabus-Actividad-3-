"""Pruebas de la implementación propia de ID3 y C4.5 (capítulo 17)."""

import math
import unittest

from megabus_ml import config, id3
from megabus_ml import preparacion as prep


class TestEntropia(unittest.TestCase):
    def test_casos_conocidos(self):
        self.assertEqual(id3.entropia(["a", "a", "a"]), 0.0)
        self.assertAlmostEqual(id3.entropia(["a", "b"]), 1.0)
        self.assertAlmostEqual(id3.entropia(["a", "b", "c"]), math.log2(3))
        self.assertEqual(id3.entropia([]), 0.0)


class TestJugarTenis(unittest.TestCase):
    """Valores publicados para el ejemplo de Quinlan (1986) y Mitchell (1997)."""

    @classmethod
    def setUpClass(cls):
        cls.datos = id3.ejemplo_jugar_tenis()
        cls.atributos = ["cielo", "temperatura", "humedad", "viento"]

    def test_entropia_inicial(self):
        self.assertAlmostEqual(id3.entropia(self.datos["jugar"]), 0.940, places=3)

    def test_ganancias(self):
        esperado = {"cielo": 0.247, "humedad": 0.152, "viento": 0.048, "temperatura": 0.029}
        for atributo, valor in esperado.items():
            self.assertAlmostEqual(id3.ganancia_informacion(self.datos, atributo, "jugar"), valor, places=3)

    def test_razon_de_ganancia_c45(self):
        self.assertAlmostEqual(id3.razon_ganancia(self.datos, "cielo", "jugar"), 0.156, places=3)

    def test_arbol_id3(self):
        arbol = id3.construir_arbol(self.datos, self.atributos, "jugar")
        self.assertEqual(arbol.atributo, "cielo")
        self.assertTrue(arbol.hijos["nublado"].es_hoja)
        self.assertEqual(arbol.hijos["nublado"].clase, "si")
        self.assertEqual(arbol.hijos["soleado"].atributo, "humedad")
        self.assertEqual(arbol.hijos["lluvioso"].atributo, "viento")
        self.assertEqual(len(id3.reglas(arbol)), 5)
        aciertos = [id3.predecir(arbol, fila) == fila["jugar"] for fila in self.datos.to_dict("records")]
        self.assertTrue(all(aciertos))

    def test_valor_nunca_visto_responde_la_mayoria(self):
        arbol = id3.construir_arbol(self.datos, self.atributos, "jugar")
        self.assertEqual(id3.predecir(arbol, {"cielo": "nevando"}), "si")


class TestID3Megabus(unittest.TestCase):
    def test_id3_prefiere_atributos_con_muchos_valores_y_c45_lo_corrige(self):
        entrenamiento, _ = prep.dividir_temporal(prep.cargar_limpio())
        tabla = id3.tabla_ganancias(entrenamiento, config.ATRIBUTOS_ID3, config.OBJETIVO_CLASIFICACION)
        raiz_id3 = tabla.sort_values("ganancia_ID3", ascending=False).iloc[0]
        raiz_c45 = tabla.sort_values("razon_ganancia_C45", ascending=False).iloc[0]
        self.assertEqual(raiz_id3["atributo"], "estacion_id")  # 39 valores distintos
        self.assertEqual(raiz_id3["valores_distintos"], 39)
        self.assertEqual(raiz_c45["atributo"], "estacion_principal")  # 2 valores
        self.assertTrue((tabla["ganancia_ID3"] >= 0).all())


if __name__ == "__main__":
    unittest.main()
