"""
Calendario de Colombia: festivos, Semana Santa y tipo de día.

Los festivos se calculan con las reglas de la Ley 51 de 1983 ("Ley Emiliani"):
algunos son fijos, otros se trasladan al lunes siguiente y otros dependen de
la fecha de Pascua. Así el modelo puede saber, para cualquier fecha, si es día
laboral, sábado o domingo/festivo, sin depender de una tabla externa.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

DIAS_SEMANA = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]

# Festivos que no se trasladan (mes, día).
_FIJOS = {
    (1, 1): "Año Nuevo",
    (5, 1): "Día del Trabajo",
    (7, 20): "Día de la Independencia",
    (8, 7): "Batalla de Boyacá",
    (12, 8): "Inmaculada Concepción",
    (12, 25): "Navidad",
}

# Festivos que se trasladan al lunes siguiente si no caen en lunes.
_TRASLADABLES = {
    (1, 6): "Reyes Magos",
    (3, 19): "San José",
    (6, 29): "San Pedro y San Pablo",
    (8, 15): "Asunción de la Virgen",
    (10, 12): "Día de la Raza",
    (11, 1): "Todos los Santos",
    (11, 11): "Independencia de Cartagena",
}


def pascua(anio: int) -> date:
    """Domingo de Pascua (algoritmo gregoriano anónimo de Meeus/Jones/Butcher)."""
    a = anio % 19
    b, c = divmod(anio, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mes = (h + l - 7 * m + 114) // 31
    dia = (h + l - 7 * m + 114) % 31 + 1
    return date(anio, mes, dia)


def _siguiente_lunes(dia: date) -> date:
    """Devuelve el mismo día si es lunes; si no, el lunes siguiente."""
    return dia + timedelta(days=(7 - dia.weekday()) % 7)


def festivos_colombia(anio: int) -> dict[date, str]:
    """Diccionario {fecha: nombre} con los festivos del año (18 hasta 2025, 19 desde 2026)."""
    festivos: dict[date, list[str]] = {}

    def agregar(dia: date, nombre: str) -> None:
        festivos.setdefault(dia, []).append(nombre)

    for (mes, dia), nombre in _FIJOS.items():
        agregar(date(anio, mes, dia), nombre)
    for (mes, dia), nombre in _TRASLADABLES.items():
        agregar(_siguiente_lunes(date(anio, mes, dia)), nombre)
    # Ley 2578 del 1 de junio de 2026: nuevo festivo trasladable desde 2026.
    if anio >= 2026:
        agregar(_siguiente_lunes(date(anio, 7, 9)), "Virgen del Rosario de Chiquinquirá")

    p = pascua(anio)
    agregar(p - timedelta(days=3), "Jueves Santo")
    agregar(p - timedelta(days=2), "Viernes Santo")
    agregar(p + timedelta(days=43), "Ascensión del Señor")
    agregar(p + timedelta(days=64), "Corpus Christi")
    agregar(p + timedelta(days=71), "Sagrado Corazón de Jesús")

    return {dia: " / ".join(nombres) for dia, nombres in sorted(festivos.items())}


def a_fecha(valor) -> date:
    """Convierte 'AAAA-MM-DD', datetime o date a date. Lanza ValueError si no se puede."""
    if isinstance(valor, datetime):
        return valor.date()
    if isinstance(valor, date):
        return valor
    try:
        return datetime.strptime(str(valor).strip(), "%Y-%m-%d").date()
    except ValueError as error:
        raise ValueError(f"Fecha inválida: '{valor}'. Use el formato AAAA-MM-DD, por ejemplo 2025-06-10.") from error


def es_festivo(valor) -> bool:
    dia = a_fecha(valor)
    return dia in festivos_colombia(dia.year)


def es_semana_santa(valor) -> bool:
    """Del Domingo de Ramos al Domingo de Pascua (semana de vacaciones escolares)."""
    dia = a_fecha(valor)
    p = pascua(dia.year)
    return p - timedelta(days=7) <= dia <= p


def tipo_dia(valor) -> str:
    """'laboral', 'sabado' o 'domingo_festivo'."""
    dia = a_fecha(valor)
    if dia.weekday() == 6 or es_festivo(dia):
        return "domingo_festivo"
    if dia.weekday() == 5:
        return "sabado"
    return "laboral"


def info_fecha(valor) -> dict:
    """Todas las variables de calendario que usa el modelo para una fecha."""
    dia = a_fecha(valor)
    return {
        "fecha": dia.isoformat(),
        "dia_semana": DIAS_SEMANA[dia.weekday()],
        "tipo_dia": tipo_dia(dia),
        "es_festivo": int(es_festivo(dia)),
        "vacaciones": int(es_semana_santa(dia)),
    }


def horas_servicio(tipo: str) -> range:
    """Horas de operación modeladas: 5:00-22:59 entre semana y sábados; 6:00-21:59 domingos y festivos."""
    return range(6, 22) if tipo == "domingo_festivo" else range(5, 23)
