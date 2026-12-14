# Actividad 3 - Métodos de aprendizaje supervisado (Megabús Pereira - Dosquebradas)

**Curso:** Inteligencia Artificial
**Autor:** Jordan Rafael Mosquera Gaviria (trabajo individual)

Árbol de decisión que predice si una estación del Megabús tendrá demanda BAJA, MEDIA o ALTA en una hora dada, a partir de la estación, el día, la hora y la lluvia. Se compara con Naive Bayes, regresión logística, KNN y Random Forest. Exactitud del árbol con datos de mayo (no vistos al entrenar): 82,2 %.


## Contenido del repositorio

| Elemento pedido | Dónde está |
|---|---|
| Archivos de fuentes de datos | `1_Fuentes_de_datos/` |
| Código fuente en Python | `2_Codigo_fuente_Python/` (cuaderno `.ipynb`, `main.py`, módulos `megabus_ml/`) |
| Documento con la descripción de los datos | `3_Descripcion_de_los_datos.pdf` |
| Documento con las pruebas realizadas | `4_Documento_de_pruebas.pdf` (47 pruebas en `2_Codigo_fuente_Python/tests/`) |
| Mapa conceptual | `6_Mapa_conceptual.pdf` |

## Cómo ejecutarlo

```bash
cd 2_Codigo_fuente_Python
pip install -r requirements.txt
python main.py entrenar
python -m unittest -v
```

También se puede abrir el cuaderno `2_Codigo_fuente_Python/Actividad3_Megabus_aprendizaje_supervisado.ipynb` en Google Colab. Más detalle en `2_Codigo_fuente_Python/README.md`.
