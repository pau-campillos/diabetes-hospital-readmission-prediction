# Predicción del reingreso hospitalario temprano en pacientes diabéticos

[🇬🇧 English](README.md) · 🇪🇸 Español

Proyecto de aprendizaje automático que predice si un paciente diabético será **readmitido en el hospital en menos de 30 días** tras el alta, usando el dataset público *Diabetes 130-US Hospitals (1999–2008)*. Compara Naïve Bayes, K-NN, árboles de decisión, SVM, ensembles de árboles y una red neuronal bajo un mismo protocolo de validación.

Realizado para la asignatura **Data Mining** (Grado en Ingeniería Informática, EPSEVG – Universitat Politècnica de Catalunya, UPC) por Pau Campillos y Lidia Gil.

## Problema

- **Tarea:** clasificación binaria. Clase 1 = reingreso en menos de 30 días; clase 0 = no reingresa o reingresa pasados 30 días.
- **Datos:** 101.766 ingresos hospitalarios y 50 columnas. Tras la limpieza: 69.987 pacientes únicos y 100 variables.
- **Dificultad principal:** fuerte desequilibrio de clases (solo el **8,98%** de los pacientes es clase 1) y clases muy solapadas.
- **Métrica principal:** F1-score de la clase 1. El accuracy engaña: un modelo que siempre predice "no reingresa" obtiene un 91% de accuracy y no detecta nada. Un modelo que siempre predice clase 1 tiene F1 = 0,165, así que ese es el mínimo a superar.

## Método

1. **Análisis exploratorio:** distribuciones, valores atípicos, correlaciones y valores ausentes (`?` y el texto `None` en las pruebas de laboratorio, que significa "prueba no realizada" y se conserva como categoría).
2. **Preprocesamiento:** solo la primera visita de cada paciente (evita fuga de datos entre train y validación), eliminación de fallecimientos y cuidados paliativos, eliminación de columnas casi vacías o constantes, agrupación de la edad y de los códigos de diagnóstico ICD-9, one-hot encoding.
3. **Protocolo de validación:** partición estratificada 80/20 train/validación y validación cruzada estratificada de 5 folds sobre train para toda decisión de ajuste. El escalador se ajusta solo con train. Semilla `42` en todo el proyecto.
4. **Modelos:** Naïve Bayes (Gaussiano y Bernoulli), K-NN, árbol de decisión, SVM (lineal, polinómica, RBF y ensemble de 5 RBF), Bagging, Random Forest, AdaBoost, XGBoost, Voting duro y blando, y un MLP en PyTorch. El desequilibrio se trata con pesos de clase.
5. **Comparación:** intervalos de confianza al 95% del accuracy y test de McNemar entre los tres mejores modelos.

Las ampliaciones fuera del enunciado están marcadas como **[EXTRA]** en el notebook y en la memoria: BernoulliNB, XGBoost y el MLP en PyTorch.

## Resultados

Evaluados sobre el conjunto de validación (13.998 pacientes, 1.257 positivos):

| Modelo | F1 (clase 1) | Precision | Recall | Accuracy |
|---|---|---|---|---|
| Random Forest | **0,2143** | 0,1375 | 0,4861 | 0,6800 |
| XGBoost [EXTRA] | 0,2113 | 0,1293 | 0,5776 | 0,6129 |
| Majority Voting (hard) | 0,2111 | 0,1296 | 0,5688 | 0,6182 |
| MLP PyTorch [EXTRA] | 0,2104 | 0,1273 | 0,6062 | 0,5913 |
| Bagging | 0,2101 | 0,1375 | 0,4447 | 0,6997 |
| Árbol de decisión (prof. 4) | 0,2098 | 0,1273 | 0,5951 | 0,5974 |
| SVM lineal | 0,2086 | 0,1285 | 0,5537 | 0,6228 |
| *Referencia trivial (siempre clase 1)* | *0,165* | *0,0898* | *1,0* | *0,0898* |

**Conclusiones principales**

- Modelos muy distintos acaban en la misma franja estrecha de F1 (0,20–0,21). El límite parece venir de la información de los datos y no de los algoritmos: factores como la adherencia al tratamiento o el apoyo familiar no están en el dataset.
- Las variables más importantes son el destino al alta, los ingresos previos del último año, el número de pruebas de laboratorio, el número de medicamentos y la duración de la estancia.
- Un árbol de decisión de 11 hojas sirve para agrupar pacientes por riesgo (hasta 3,6 veces la tasa media de reingreso), aunque no puede predecir con certeza un paciente concreto.
- Recomendamos Random Forest como modelo principal. XGBoost o Voting son mejores si la prioridad es detectar más reingresos, a costa de más falsas alarmas.

La discusión completa, las tablas y las limitaciones están en la [memoria](docs/report_ca.docx) (también en [inglés](docs/report_en.docx)) y en la [presentación](docs/presentation_ca.pptx) (en catalán).

## Figuras

![Comparación global de modelos](docs/figures/00_global_model_comparison.png)

| Random Forest: 15 variables principales | Ensembles: F1 según nº de estimadores |
|---|---|
| ![Importancia de variables Random Forest](docs/figures/15_random_forest_top15_importance.png) | ![Ensembles F1 según n_estimators](docs/figures/16_ensembles_f1_vs_n_estimators.png) |

![Árbol de decisión óptimo (profundidad 4, 11 hojas)](docs/figures/10_decision_tree_optimal.png)

Todas las figuras del análisis están en [`docs/figures/`](docs/figures/). Salen del notebook ejecutado, así que sus etiquetas están en catalán (salvo la comparación global, creada a partir de la tabla final del notebook).

## Estructura del repositorio

```
.
├── notebooks/
│   └── diabetes_code_readmission_analysis.ipynb   # análisis completo, con resultados
├── src/
│   └── diabetes_readmission_analysis.py           # el mismo código exportado como script
├── data/
│   └── README.md                                  # dónde descargar el dataset
├── docs/
│   ├── report_en.docx                             # memoria (inglés)
│   ├── report_ca.docx                             # memoria (catalán, original)
│   ├── presentation_ca.pptx                       # presentación (catalán)
│   └── figures/                                   # todas las figuras del análisis
├── results/                                       # archivos generados (CSV limpio, figuras)
├── requirements.txt
├── LICENSE
├── README.md
└── README.es.md
```

## Cómo ejecutarlo

Necesitas Python 3.10 o superior.

```bash
# 1. Clonar el repositorio
git clone https://github.com/<tu-usuario>/diabetes-readmission-prediction.git
cd diabetes-readmission-prediction

# 2. Crear un entorno virtual e instalar las dependencias
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Descargar el dataset (ver data/README.md) y guardarlo como data/diabetic_data.csv

# 4. Ejecutar el notebook desde la carpeta notebooks/
cd notebooks
jupyter notebook diabetes_code_readmission_analysis.ipynb
```

Para ejecutarlo como script: `cd src && python diabetes_readmission_analysis.py`.

**Notas**

- Ejecuta todas las celdas de arriba abajo: los bloques posteriores reutilizan variables de los anteriores.
- Algunas búsquedas son lentas (por ejemplo, la rejilla de la SVM RBF tardó unos 9 minutos en nuestra ejecución). No hace falta GPU.
- Los comentarios del código y los mensajes impresos están en catalán.
- Los resultados pueden variar ligeramente según la versión de las librerías y la máquina.

## Datos y referencias

- Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008* [Dataset]. UCI Machine Learning Repository.
- Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records*. BioMed Research International, 2014, 781670.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825–2830.
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD '16.
- Paszke, A. et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 32.

## Aviso

Es un proyecto académico. Los modelos **no** están validados para uso clínico.

## Licencia

El código se publica bajo la [licencia MIT](LICENSE). El dataset pertenece a sus autores y está sujeto a la licencia indicada en la página de UCI.
