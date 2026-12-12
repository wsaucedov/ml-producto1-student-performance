# Predicción de la nota final en educación secundaria con k-NN

Producto 1 del proyecto integrador · *Machine Learning y Deep Learning* · Escuela de Posgrado – UPG de Ingeniería y Arquitectura, Universidad Peruana Unión.
Docente: Johann A. Ospina-Galindez · Autor: Dr. Walter Saucedo Vega (trabajo individual).

## Problema

¿Qué tan bien puede predecirse la nota final de un estudiante de secundaria en lengua portuguesa (`G3`, escala 0–20) con información disponible al inicio del año (demografía, familia, hábitos y trayectoria escolar), **sin usar las notas parciales** `G1` y `G2`?

- **Tarea:** regresión.
- **Métrica principal:** RMSE (puntos de nota); complementarias: MAE y R².
- **Modelos:** modelo trivial (media) y k vecinos más cercanos (k-NN), con k elegido en un conjunto de validación.
- **Uso previsto:** alerta temprana; el error más costoso es sobrestimar la nota de un estudiante que terminará desaprobando.

## Datos

| Elemento | Detalle |
|---|---|
| Fuente | Cortez, P. (2008). *Student performance* [Conjunto de datos]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T |
| Licencia | CC BY 4.0 |
| Archivo | `student-por.csv` (separador `;`): 649 estudiantes, 30 predictores + `G1`, `G2`, `G3` |
| Datos personales | No contiene nombres ni identificadores |
| Tratamiento | Se excluyen `G1` y `G2` (fuga de información) y los 15 estudiantes con `G3 = 0` (abandono); quedan 634 observaciones |

El notebook descarga el archivo desde una copia pública e idéntica alojada en el repositorio de ejemplos de *Regression and Other Stories* (Gelman, Hill y Vehtari, 2020):
`https://raw.githubusercontent.com/avehtari/ROS-Examples/master/Student/data/student-por.csv`.
Se incluye además una copia en `data/student-por.csv`; para usarla, cambie `DATA_URL` por la URL *raw* de este repositorio.

## Estructura

```
├── Producto1_StudentPerformance.ipynb   # notebook completo (desarrollado desde S01_Producto1_Plantilla.ipynb)
├── data/
│   └── student-por.csv                  # copia de los datos (CC BY 4.0, Cortez, 2008)
├── notebooks/
│   └── S03_Avance_no_lineal_no_supervisado.ipynb   # semana 3, ejecutado con salidas
├── resultados/
│   └── semana3/                         # fig01…fig11 y tabla1…tabla5
├── informes/
│   └── S03_Interpretaciones.docx        # informe de interpretaciones, semana 3
├── requirements.txt
└── README.md
```

## Ejecución

**Google Colab (recomendado):** abra el notebook desde GitHub en Colab y ejecute *Entorno de ejecución → Reiniciar y ejecutar todas*. No requiere subir archivos: los datos se cargan desde la URL.

**Local:**

```bash
pip install -r requirements.txt
jupyter notebook Producto1_StudentPerformance.ipynb
```

Todas las particiones usan semillas fijas (`SEMILLA = 2026`; semillas 1–5 en el análisis de variabilidad), por lo que los resultados son reproducibles. El notebook se verificó con Python 3.12, numpy 2.5, pandas 3.0, scikit-learn 1.9 y matplotlib 3.11; la última celda imprime las versiones del entorno en uso.

## Resultados principales (conjunto de prueba, n = 127)

| Modelo | RMSE | MAE | R² |
|---|---|---|---|
| Trivial (media) | 2.58 | 2.12 | −0.01 |
| k-NN (k = 35) | 2.38 | 1.94 | 0.13 |

El k-NN reduce el RMSE en 7.6 %, pero predice notas en un rango estrecho (10.3–14.1) y no identifica a ninguno de los 19 estudiantes que desaprobaron. El k óptimo varía entre 7 y 50 según la partición.

## Semana 3 · Modelos no lineales y estructura de los datos

- Ningún modelo no lineal supera a la línea base: Ridge obtiene el menor RMSE de validación cruzada (2.23 ± 0.11 puntos) y la SVM con kernel radial queda empatada (2.25); k-NN (2.34) y el árbol podado (2.46) son peores. La relación entre predictores y nota es aproximadamente lineal y débil (R² ≈ 0.2).
- Sobre el mismo conjunto de prueba del Producto 1, Ridge baja el RMSE de 2.38 (k-NN) a 2.28. El árbol podado (7 hojas) da reglas de alerta legibles: haber desaprobado algún curso y no aspirar a la educación superior llevan a notas medias por debajo de 10.
- Las variables son poco redundantes (18 de 56 componentes para el 80 % de la varianza). CP1 resume un estilo de vida de riesgo (alcohol, salidas, desaprobaciones, inasistencias) y CP2, el capital educativo familiar.
- Los estudiantes forman un continuo sin grupos naturales (silueta 0.13; DBSCAN encuentra una sola densidad). Aun así, el corte de k-means en K = 2 separa un grupo de riesgo (27 %) con 2 puntos menos de nota y el triple de desaprobados (25.9 % frente a 8.8 %).

Notebook: [`notebooks/S03_Avance_no_lineal_no_supervisado.ipynb`](notebooks/S03_Avance_no_lineal_no_supervisado.ipynb) · Informe: [`informes/S03_Interpretaciones.docx`](informes/S03_Interpretaciones.docx) · Figuras y tablas: [`resultados/semana3/`](resultados/semana3/)

## Licencia y citación

Los datos se distribuyen bajo CC BY 4.0; cite a Cortez (2008) y a Cortez y Silva (2008) al reutilizarlos.
