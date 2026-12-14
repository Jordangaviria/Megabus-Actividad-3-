"""Pruebas de las fuentes de datos, del dataset generado y de la limpieza."""

import unittest

import pandas as pd

from megabus_ml import config, generar_datos
from megabus_ml import preparacion as prep
from megabus_ml.calendario import horas_servicio

COLUMNAS = [
    "fecha", "dia_semana", "tipo_dia", "es_festivo", "vacaciones", "hora", "estacion_id", "estacion",
    "tipo_estacion", "zona", "num_lineas", "estacion_principal", "distancia_centro_km", "lluvia_mm",
    "pasajeros", "nivel_demanda",
]


class TestFuentesReales(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mensual = pd.read_csv(config.ARCHIVO_DEMANDA_MENSUAL)
        cls.anual = pd.read_csv(config.ARCHIVO_DEMANDA_ANUAL)

    def total_anual(self, sistema, anio):
        fila = self.anual[(self.anual["sistema"] == sistema) & (self.anual["anio"] == anio)]
        return int(fila["pasajeros"].iloc[0])

    def test_meses_suman_el_total_anual(self):
        for sistema, anio in [("megabus", 2024), ("megabus", 2025), ("megacable", 2025)]:
            meses = self.mensual[(self.mensual["sistema"] == sistema) & (self.mensual["anio"] == anio)]
            self.assertEqual(int(meses["pasajeros"].sum()), self.total_anual(sistema, anio), f"{sistema} {anio}")

    def test_dane_coincide_con_megabus_en_el_tercer_trimestre_2025(self):
        etup = pd.read_csv(config.ARCHIVO_ETUP)
        dane = etup[(etup["anio"] == 2025) & (etup["trimestre"] == 3)]["pasajeros_miles"].iloc[0] * 1000
        m = self.mensual
        megabus = m[(m["sistema"] == "megabus") & (m["anio"] == 2025) & m["mes"].isin([7, 8, 9])]["pasajeros"].sum()
        self.assertAlmostEqual(dane / megabus, 1.0, delta=0.001)


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.crudo = prep.cargar()
        cls.limpio, cls.reporte = prep.limpiar(cls.crudo)
        cls.estaciones = pd.read_csv(config.ARCHIVO_ESTACIONES)

    def test_columnas(self):
        self.assertEqual(list(self.crudo.columns), COLUMNAS)

    def test_39_estaciones_de_la_actividad_2(self):
        self.assertEqual(len(self.estaciones), 39)
        self.assertEqual(set(self.limpio["estacion_id"]), set(self.estaciones["estacion_id"]))
        self.assertEqual(set(self.estaciones["tipo_estacion"]), {"intercambiador", "sencilla", "estacion_cable"})

    def test_periodo_marzo_a_mayo_2025(self):
        self.assertEqual(self.limpio["fecha"].min(), "2025-03-01")
        self.assertEqual(self.limpio["fecha"].max(), "2025-05-31")
        self.assertEqual(self.limpio["fecha"].nunique(), 92)

    def test_limpieza(self):
        self.assertGreater(self.reporte.duplicados_eliminados, 0)
        self.assertGreater(self.reporte.filas_sin_pasajeros, 0)
        self.assertGreater(self.reporte.lluvia_faltante_completada, 0)
        self.assertEqual(self.limpio.duplicated().sum(), 0)
        self.assertEqual(int(self.limpio[COLUMNAS].isna().sum().sum()), 0)
        self.assertTrue((self.limpio["pasajeros"] >= 0).all())
        self.assertTrue((self.limpio["lluvia_mm"] >= 0).all())

    def test_horas_dentro_del_horario_de_servicio(self):
        for tipo, grupo in self.limpio.groupby("tipo_dia"):
            self.assertTrue(grupo["hora"].isin(list(horas_servicio(tipo))).all(), tipo)

    def test_etiqueta_coincide_con_los_umbrales(self):
        esperado = generar_datos.nivel_demanda(self.limpio["pasajeros"].astype(float))
        self.assertTrue((esperado == self.limpio["nivel_demanda"]).all())

    def test_umbrales_salen_de_los_percentiles_de_entrenamiento(self):
        entrenamiento, _ = prep.dividir_temporal(self.limpio)
        p50, p85 = entrenamiento["pasajeros"].quantile([0.5, 0.85])
        self.assertLessEqual(abs(p50 - config.UMBRAL_MEDIA), 5)
        self.assertLessEqual(abs(p85 - config.UMBRAL_ALTA), 5)

    def test_calibracion_con_los_totales_reales(self):
        """Cada mes de la muestra suma lo mismo que reportó Megabús S.A. (tolerancia 1,5 %)."""
        mensual = pd.read_csv(config.ARCHIVO_DEMANDA_MENSUAL)
        real = mensual[(mensual["sistema"] == "megabus") & (mensual["anio"] == 2025)].set_index("mes")["pasajeros"]
        troncal = self.limpio[self.limpio["zona"] != "megacable"]
        simulado = troncal.groupby(pd.to_datetime(troncal["fecha"]).dt.month)["pasajeros"].sum()
        for mes, total in simulado.items():
            self.assertAlmostEqual(total / real[mes], 1.0, delta=0.015, msg=f"mes {mes}")

    def test_participacion_de_las_estaciones_principales(self):
        """Cuba 26,53 %, Dosquebradas 14,54 %, El Viajero 7,83 % (estudio de validaciones, 2016)."""
        troncal = self.limpio[self.limpio["zona"] != "megacable"]
        participacion = troncal.groupby("estacion_id")["pasajeros"].sum() / troncal["pasajeros"].sum() * 100
        for estacion, esperado in [("cuba", 26.53), ("dosquebradas", 14.54), ("el_viajero", 7.83)]:
            self.assertAlmostEqual(participacion[estacion], esperado, delta=1.0, msg=estacion)

    def test_division_temporal_sin_fuga_de_informacion(self):
        entrenamiento, prueba = prep.dividir_temporal(self.limpio)
        self.assertLess(entrenamiento["fecha"].max(), prueba["fecha"].min())
        self.assertEqual(len(entrenamiento) + len(prueba), len(self.limpio))


class TestGenerador(unittest.TestCase):
    def test_misma_semilla_mismos_datos(self):
        argumentos = dict(fecha_inicio="2025-03-03", fecha_fin="2025-03-09", estaciones_ids=["cuba", "victoria"],
                          con_defectos=False)
        a = generar_datos.generar(semilla=7, **argumentos)
        b = generar_datos.generar(semilla=7, **argumentos)
        c = generar_datos.generar(semilla=8, **argumentos)
        pd.testing.assert_frame_equal(a, b)
        self.assertFalse(a["pasajeros"].equals(c["pasajeros"]))
        self.assertEqual(set(a["estacion_id"]), {"cuba", "victoria"})

    def test_perfiles_horarios_suman_uno(self):
        for clave, perfil in generar_datos.perfiles_horarios().items():
            self.assertAlmostEqual(sum(perfil.values()), 1.0, places=9, msg=str(clave))


if __name__ == "__main__":
    unittest.main()
