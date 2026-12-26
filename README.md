# Predicción de la nota final en educación secundaria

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
│   ├── S03_Avance_no_lineal_no_supervisado.ipynb   # semana 3, ejecutado con salidas
│   ├── Producto2_Estudio_comparativo.ipynb         # Producto 2, ejecutado con salidas
│   └── S05_Metricas_y_validacion.ipynb             # sesión 5, ejecutado con salidas
├── resultados/
│   ├── semana3/                         # fig01…fig11 y tabla1…tabla5
│   ├── producto2/                       # figuras 1–6 y tablas 1–5 del Producto 2
│   └── sesion5/                         # figuras S1–S3 y tablas S1–S6 de la sesión 5
├── informes/
│   ├── S03_Interpretaciones.docx        # informe de interpretaciones, semana 3
│   ├── Producto2_Informe.docx           # informe del estudio comparativo
│   └── S05_Metricas_y_protocolo_validacion.docx   # métricas y protocolo de validación, sesión 5
├── requirements.txt                     # versiones exactas, incluidas xgboost y lightgbm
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

## Producto 2 · Estudio comparativo de modelos

- Se compararon ocho modelos con el mismo protocolo (búsqueda de hiperparámetros con validación cruzada interna, validación cruzada de 5 particiones y una evaluación única en prueba): Ridge (línea base), k-NN, árbol podado, random forest, HistGradientBoosting, XGBoost, LightGBM y stacking.
- El stacking (RMSE 2.17 ± 0.10) y el random forest (2.18 ± 0.11) obtienen los menores errores, pero solo 0.06 puntos por debajo de Ridge (2.23 ± 0.11), menos que la variabilidad entre particiones. En prueba, el random forest logra RMSE 2.14 y R² 0.30, frente a 2.28 y 0.21 de Ridge.
- Se eligió el random forest para la unidad III: gana a Ridge en 4 de 5 particiones, es casi igual al stacking y se ajusta unas 11 veces más rápido. Promediar funcionó mejor que el boosting, coherente con una señal débil y sin grupos naturales.
- Las desaprobaciones previas y la aspiración a la educación superior dominan la importancia por permutación. Todos los modelos sobrestiman a quienes desaprueban (el random forest detecta a 7 de 19), por lo que la unidad III evaluará también la formulación como clasificación.

Notebook: [`notebooks/Producto2_Estudio_comparativo.ipynb`](notebooks/Producto2_Estudio_comparativo.ipynb) · Informe: [`informes/Producto2_Informe.docx`](informes/Producto2_Informe.docx) · Figuras y tablas: [`resultados/producto2/`](resultados/producto2/)

## Sesión 5 · Métricas y protocolo de validación

- **Métricas.** Principal: RMSE. Secundarias: MAE, PR-AUC y AUC-ROC para detectar a quienes desaprueban (G3 < 10; prevalencia 0.13), sensibilidad y precisión de la alerta con un umbral elegido en validación (F2), y pendiente de calibración.
- **Esquema.** k-fold de 5 particiones estratificado por escuela × nivel de nota y repetido 5 veces (25 estimaciones). El conjunto de prueba (127 estudiantes) sigue reservado y se usará una sola vez en el Producto 3.
- **Auditoría de fuga.** Diccionario de datos con el momento de registro de cada variable. Se excluye `absences` (registro escolar del año en curso). No hay duplicados ni identificadores, y todo el preprocesamiento está dentro de un `Pipeline`.
- **Reevaluación.** Sin `absences`, el RMSE de los modelos sube entre 0.03 y 0.06 puntos. Con el nuevo esquema, el random forest (2.16 ± 0.18) gana a Ridge (2.25 ± 0.17) en 23 de 25 particiones. La validación anidada muestra un optimismo de 0.01 puntos o menos por la selección de hiperparámetros.

Notebook: [`notebooks/S05_Metricas_y_validacion.ipynb`](notebooks/S05_Metricas_y_validacion.ipynb) · Documento: [`informes/S05_Metricas_y_protocolo_validacion.docx`](informes/S05_Metricas_y_protocolo_validacion.docx) · Figuras y tablas: [`resultados/sesion5/`](resultados/sesion5/)

## Licencia y citación

Los datos se distribuyen bajo CC BY 4.0; cite a Cortez (2008) y a Cortez y Silva (2008) al reutilizarlos.
