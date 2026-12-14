"""Pruebas del componente de predicción y de la línea de comandos."""

import subprocess
import sys
import unittest
from pathlib import Path

from megabus_ml import config
from megabus_ml.predecir import PredictorDemanda, normalizar

RAIZ = Path(__file__).resolve().parent.parent


class TestPredictor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = PredictorDemanda()

    def test_cuba_en_hora_pico_es_alta(self):
        r = self.p.predecir("Cuba", "2025-06-10", 7)  # martes, 7 a. m.
        self.assertEqual(r["nivel"], "ALTA")
        self.assertGreater(r["pasajeros_estimados"], 1000)
        self.assertEqual(r["tipo_dia"], "laboral")

    def test_villa_santana_domingo_temprano_es_baja(self):
        r = self.p.predecir("Villa Santana", "2025-06-15", 6)
        self.assertEqual(r["nivel"], "BAJA")
        self.assertLess(r["pasajeros_estimados"], config.UMBRAL_MEDIA)

    def test_estacion_del_centro_en_pico_de_la_tarde_es_alta(self):
        self.assertEqual(self.p.predecir("Del Café", "2025-06-12", 18)["nivel"], "ALTA")

    def test_probabilidades(self):
        r = self.p.predecir("Victoria", "2025-06-13", 18, lluvia_mm=4.5)
        self.assertEqual(list(r["probabilidades"]), config.CLASES)
        self.assertAlmostEqual(sum(r["probabilidades"].values()), 1.0, delta=0.002)
        self.assertEqual(r["nivel"], max(r["probabilidades"], key=r["probabilidades"].get))

    def test_reconoce_festivos(self):
        r = self.p.predecir("Dosquebradas", "2025-06-23", 7)  # Corpus Christi
        self.assertTrue(r["es_festivo"])
        self.assertEqual(r["tipo_dia"], "domingo_festivo")

    def test_nombres_de_estacion_flexibles(self):
        for texto in ["dosquebradas", "INTERCAMBIADOR DOSQUEBRADAS", "Intercambiador_Dosquebradas", " Dosquebradas "]:
            self.assertEqual(self.p.buscar_estacion(texto).name, "dosquebradas", texto)
        self.assertEqual(self.p.buscar_estacion("del cafe").name, "del_cafe")
        self.assertEqual(normalizar("Batallón"), "batallon")

    def test_estacion_inexistente_sugiere(self):
        with self.assertRaisesRegex(ValueError, "Quiso decir: Intercambiador Cuba"):
            self.p.predecir("Cubba", "2025-06-10", 7)
        with self.assertRaisesRegex(ValueError, "no encontrada"):
            self.p.predecir("xyz", "2025-06-10", 7)

    def test_hora_fuera_de_servicio(self):
        with self.assertRaisesRegex(ValueError, "fuera del horario"):
            self.p.predecir("Cuba", "2025-06-15", 5)  # domingo: abre a las 6
        with self.assertRaisesRegex(ValueError, "fuera del horario"):
            self.p.predecir("Cuba", "2025-06-10", 23)

    def test_entradas_invalidas(self):
        with self.assertRaisesRegex(ValueError, "Fecha inválida"):
            self.p.predecir("Cuba", "10/06/2025", 7)
        with self.assertRaisesRegex(ValueError, "negativa"):
            self.p.predecir("Cuba", "2025-06-10", 7, lluvia_mm=-1)
        with self.assertRaisesRegex(ValueError, "Hora inválida"):
            self.p.predecir("Cuba", "2025-06-10", "siete")

    def test_la_explicacion_es_una_regla_coherente_con_la_prediccion(self):
        for caso in [("Cuba", "2025-06-10", 7), ("Victoria", "2025-06-13", 18, 4.5), ("Ormaza", "2025-06-11", 11)]:
            r = self.p.predecir(*caso)
            self.assertTrue(r["regla"].startswith("SI "), caso)
            self.assertIn(f"ENTONCES {r['nivel']}", r["regla"])
            self.assertEqual(r["clase_regla"], r["nivel"])


class TestLineaDeComandos(unittest.TestCase):
    def correr(self, *argumentos):
        return subprocess.run([sys.executable, "main.py", *argumentos], cwd=RAIZ, capture_output=True, text=True,
                              timeout=300)

    def test_predecir_por_consola(self):
        r = self.correr("predecir", "-e", "Cuba", "-f", "2025-06-10", "-H", "7")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Nivel de demanda predicho: ALTA", r.stdout)

    def test_error_controlado(self):
        r = self.correr("predecir", "-e", "Estacion Fantasma", "-f", "2025-06-10", "-H", "7")
        self.assertEqual(r.returncode, 1)
        self.assertIn("Error: Estación no encontrada", r.stdout)


if __name__ == "__main__":
    unittest.main()
