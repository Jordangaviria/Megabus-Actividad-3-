"""Pruebas del calendario de Colombia (festivos, Pascua, tipo de día)."""

import unittest
from datetime import date

from megabus_ml.calendario import es_semana_santa, festivos_colombia, info_fecha, pascua, tipo_dia

# Calendario oficial de festivos de Colombia 2025 (18 días).
FESTIVOS_2025 = {
    date(2025, 1, 1), date(2025, 1, 6), date(2025, 3, 24), date(2025, 4, 17), date(2025, 4, 18),
    date(2025, 5, 1), date(2025, 6, 2), date(2025, 6, 23), date(2025, 6, 30), date(2025, 7, 20),
    date(2025, 8, 7), date(2025, 8, 18), date(2025, 10, 13), date(2025, 11, 3), date(2025, 11, 17),
    date(2025, 12, 8), date(2025, 12, 25),
}


class TestCalendario(unittest.TestCase):
    def test_pascua(self):
        self.assertEqual(pascua(2024), date(2024, 3, 31))
        self.assertEqual(pascua(2025), date(2025, 4, 20))
        self.assertEqual(pascua(2026), date(2026, 4, 5))

    def test_festivos_2025_coinciden_con_el_calendario_oficial(self):
        # 18 festivos, pero San Pedro y Sagrado Corazón caen ambos el 30 de junio: 17 fechas.
        self.assertEqual(set(festivos_colombia(2025)), FESTIVOS_2025)
        self.assertIn("San Pedro", festivos_colombia(2025)[date(2025, 6, 30)])

    def test_festivo_nuevo_ley_2578_de_2026(self):
        festivos = festivos_colombia(2026)
        self.assertEqual(len(festivos), 19)
        self.assertIn(date(2026, 7, 13), festivos)  # 9 de julio trasladado al lunes
        self.assertNotIn(date(2025, 7, 14), festivos_colombia(2025))  # antes de la ley no existía

    def test_tipo_de_dia(self):
        self.assertEqual(tipo_dia("2025-03-04"), "laboral")  # martes
        self.assertEqual(tipo_dia("2025-03-08"), "sabado")
        self.assertEqual(tipo_dia("2025-03-09"), "domingo_festivo")
        self.assertEqual(tipo_dia("2025-03-24"), "domingo_festivo")  # lunes festivo de San José

    def test_semana_santa_son_vacaciones(self):
        self.assertTrue(es_semana_santa("2025-04-13"))  # Domingo de Ramos
        self.assertTrue(es_semana_santa("2025-04-16"))
        self.assertTrue(es_semana_santa("2025-04-20"))  # Domingo de Pascua
        self.assertFalse(es_semana_santa("2025-04-21"))
        self.assertEqual(info_fecha("2025-04-15")["vacaciones"], 1)

    def test_fecha_invalida(self):
        with self.assertRaises(ValueError):
            tipo_dia("10/06/2025")
        with self.assertRaises(ValueError):
            tipo_dia("2025-02-30")


if __name__ == "__main__":
    unittest.main()
