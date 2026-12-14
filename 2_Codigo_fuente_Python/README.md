# Aprendizaje supervisado sobre la demanda del Megabús (Pereira – Dosquebradas)

**Curso:** Inteligencia Artificial · **Actividad 3:** Métodos de aprendizaje supervisado
**Autor:** Jordan Rafael Mosquera Gaviria · Corporación Universitaria Iberoamericana
**Lenguaje:** Python 3.10 o superior (probado con Python 3.12 y 3.13)

Continuación del proyecto de la Actividad 2 (rutas en el Megabús con reglas y búsqueda). Aquí se entrena un
**árbol de decisión** que predice si una estación tendrá demanda **BAJA, MEDIA o ALTA** en una hora determinada,
según la estación, el día, la hora y la lluvia. Se compara con otros métodos supervisados (Naive Bayes, regresión
logística, KNN y Random Forest) y, como complemento, se predice el número de pasajeros (regresión).

## Estructura de la carpeta de la actividad

```
Actividad 3 - Métodos de aprendizaje supervisado/
├── 1_Fuentes_de_datos/
│   ├── megabus_demanda_estaciones.csv     dataset de muestra (63.303 filas, estación × hora, mar-may 2025)
│   ├── estaciones.csv                     las 39 estaciones de la Actividad 2
│   └── fuentes_reales/                    cifras públicas usadas para calibrar la muestra
├── 2_Codigo_fuente_Python/                (esta carpeta)
│   ├── Actividad3_Megabus_aprendizaje_supervisado.ipynb   cuaderno paso a paso, con resultados
│   ├── main.py                            programa por línea de comandos
│   ├── megabus_ml/                        código fuente (módulos)
│   ├── tests/                             47 pruebas automáticas
│   ├── resultados/                        métricas, reglas y 11 gráficas
│   └── requirements.txt
├── 3_Descripcion_de_los_datos.pdf
├── 4_Documento_de_pruebas.pdf
└── 5_Video_explicativo
```

## Cómo ejecutarlo sin instalar nada (Google Colab)

1. En Google Drive, abre `2_Codigo_fuente_Python` y haz doble clic en el cuaderno `.ipynb` → **Abrir con Google Colaboratory**.
2. Menú **Entorno de ejecución → Ejecutar todas** y acepta conectar Google Drive.
3. Tarda unos 2 minutos. El cuaderno ya trae guardados los resultados, así que también se puede leer sin ejecutarlo.

Si la carpeta te la compartieron, primero agrégala a tu unidad: clic derecho → *Organizar* → *Agregar acceso directo* → *Mi unidad*.

## Cómo ejecutarlo en un computador con Python

```bash
pip install -r requirements.txt
python main.py entrenar                                   # flujo completo; guarda todo en resultados/
python main.py predecir -e Cuba -f 2025-06-10 -H 7        # predicción con explicación
python main.py predecir -e "Victoria" -f 2025-06-13 -H 18 -l 4.5
python main.py id3                                        # ganancia de información (ID3) y razón de ganancia (C4.5)
python main.py reglas                                     # reglas SI-ENTONCES del árbol de 4 niveles
python main.py generar-datos                              # vuelve a generar el dataset (semilla 2025)
python -m unittest -v                                     # pruebas automáticas
```

## Módulos

| Archivo | Qué hace |
|---|---|
| `megabus_ml/config.py` | Rutas, semilla, periodo, umbrales de las clases y variables del modelo |
| `megabus_ml/calendario.py` | Festivos de Colombia (Ley Emiliani y Ley 2578 de 2026), Semana Santa y tipo de día |
| `megabus_ml/generar_datos.py` | Genera la muestra calibrada con las cifras reales |
| `megabus_ml/preparacion.py` | Carga, limpieza, variables nuevas, división temporal y *one-hot* |
| `megabus_ml/id3.py` | ID3 y C4.5 programados a mano: entropía, ganancia, razón de ganancia y árbol recursivo |
| `megabus_ml/modelos.py` | Árbol de decisión, búsqueda de hiperparámetros, poda, comparación y regresión |
| `megabus_ml/reglas.py` | Convierte el árbol de scikit-learn en reglas SI-ENTONCES legibles |
| `megabus_ml/evaluacion.py` | Gráficas y matriz de confusión |
| `megabus_ml/predecir.py` | Componente de predicción con explicación |

## Resultados principales (prueba con mayo de 2025, datos que el modelo no vio)

| Modelo | Exactitud |
|---|---|
| **Árbol de decisión optimizado** (entropía, mín. 10 ejemplos por hoja, poda α = 0,0001) | **82,2 %** |
| Random Forest (200 árboles) | 82,0 % |
| KNN (k = 15) | 79,4 % |
| Regresión logística | 74,0 % |
| Árbol de decisión explicativo (4 niveles, 16 reglas) | 67,3 % |
| Naive Bayes gaussiano | 55,8 % |
| Línea base (siempre la clase más frecuente) | 47,2 % |

## Fuentes

- Megabús S.A. (2025). *Informe previo de rendición de cuentas 2025*. https://megabus.gov.co
- DANE (2026). *Encuesta de Transporte Urbano de Pasajeros (ETUP), III trimestre 2026*. https://www.dane.gov.co
- Jiménez Narváez, M. L. y Soto Mejía, J. A. (2016). Utilización de tarjetas inteligentes para estimar matrices
  origen-destino. Aplicación al sistema Megabús, Pereira. *Ciencia e Ingeniería Neogranadina, 26*(2), 73-93.
- Palma Méndez, J. T. y Marín Morales, R. (2008). *Inteligencia artificial: métodos, técnicas y aplicaciones*,
  cap. 17. McGraw-Hill.
