# Spaceship Titanic — ML Challenge (Actividad Grupal)

Solución completa, reproducible y modular de *Machine Learning* (combinando técnicas **supervisadas** y **no supervisadas**) para el reto [**Spaceship Titanic**](https://www.kaggle.com/competitions/spaceship-titanic) de Kaggle.

## Equipo

- **William Matiz Delgado** — Arquitectura de pipelines, modelado supervisado, optimización de hiperparámetros, *ensembles* e integración del repositorio (`src/preprocessing.py`, `04_modeling_optimization.ipynb`).
- **María Daniela Blanco Araya** — Comprensión del problema, análisis exploratorio de datos (EDA), depuración del resumen de nulos, verificación de hipótesis e interpretación de visualizaciones (`01_eda.ipynb`).
- **Gorka Escalante Ibañez** — Limpieza lógica con verificación de coherencia, ingeniería de características, análisis no supervisado (PCA, K-Means e Isolation Forest) y contraste de impacto predictivo (`02_preprocessing_fe.ipynb`, `03_unsupervised_analysis.ipynb`).
- **Gabriel Sebastián Villarreal Ortega** — Evaluación *Out-of-Fold*, interpretabilidad (*Permutation Importance*), auditoría de errores por planeta con intervalos de Wilson al 95 %, `submission.csv` y edición del informe técnico (`05_evaluation_error_analysis.ipynb`, `results/auditoria_errores_Gabriel.csv`).

## Resumen de resultados

| Etapa / Modelo | Accuracy (CV 5-fold) | F1-Score | ROC-AUC | Log-Loss |
| :--- | :---: | :---: | :---: | :---: |
| 1. Baseline Crudo (`LogisticRegression`) | 78.60 % ± 0.96 % | 0.7901 | 0.8702 | 0.4489 |
| 2. + Ingeniería de Características (`LogReg`) | 79.95 % ± 0.62 % | 0.8073 | 0.8754 | 0.4425 |
| 3. + No Supervisado K-Means/IsoForest (`LogReg`) | 79.88 % ± 0.66 % | 0.8063 | 0.8772 | 0.4397 |
| 4. `HistGradientBoosting` Base (FE + No Sup.) | 80.90 % ± 0.90 % | 0.8094 | 0.9040 | 0.3821 |
| **5. `HistGradientBoosting (Tuned)` (Modelo Final)** | **81.21 % ± 0.77 %** | **0.8151** | **0.9049** | **0.3787** |
| *Ensemble Soft Voting* (`HGB + GB + RF + LR`) | 81.11 % ± 0.64 % | 0.8163 | 0.9038 | 0.3845 |
| Auditoría `StratifiedGroupKFold` (por `Group`) | 81.02 % ± 0.89 % | 0.8154 | 0.9037 | 0.3845 |

## Estructura del repositorio

```text
spaceship-titanic-ml/
├── data/
│   ├── raw/                  # train.csv, test.csv, sample_submission.csv
│   └── processed/            # train_fe.csv, test_fe.csv generados en el notebook 02
├── notebooks/
│   ├── 01_eda.ipynb                      # Análisis exploratorio, nulos, outliers e hipótesis
│   ├── 02_preprocessing_fe.ipynb         # Imputación por reglas de dominio e ingeniería de features
│   ├── 03_unsupervised_analysis.ipynb    # PCA, K-Means (arquetipos) e Isolation Forest
│   ├── 04_modeling_optimization.ipynb    # Ablación, 7 modelos, RandomizedSearchCV y curvas de aprendizaje
│   └── 05_evaluation_error_analysis.ipynb# Métricas OOF, ROC/PR, Permutation Importance, errores y submission
├── src/
│   └── preprocessing.py      # Pipelines y transformadores reutilizables (0 data leakage)
├── results/
│   ├── figures/                       # 12 figuras en alta resolución (fig01–fig12)
│   ├── metrics/                       # Tablas CSV/JSON con todas las métricas y parámetros
│   ├── auditoria_errores_Gabriel.csv  # Auditoría de errores por planeta con IC Wilson 95 %
│   └── submission.csv                 # Archivo listo para enviar a Kaggle (4 277 predicciones)
├── Informe_Tecnico_Spaceship_Titanic.pdf  # Informe técnico en PDF (12 páginas)
├── requirements.txt                       # Dependencias estándar de Python
└── README.md                              # Esta documentación
```

## Requisitos e instalación

El proyecto utiliza únicamente librerías estándar del ecosistema científico de Python (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `scipy`), con semilla fija (`RANDOM_STATE = 42`) para garantizar reproducibilidad completa.

```bash
pip install -r requirements.txt
```

### Obtención de los datos
Los archivos `train.csv`, `test.csv` y `sample_submission.csv` ya están incluidos en `data/raw/`. Alternativamente pueden descargarse desde Kaggle con la CLI oficial:

```bash
kaggle competitions download -c spaceship-titanic -p data/raw --unzip
```

## Ejecución paso a paso

Ejecutar los notebooks en orden numérico desde la carpeta `notebooks/`:

1. `01_eda.ipynb`: estadísticas descriptivas, validación de hipótesis de dominio y gráficos exploratorios (`fig01`–`fig04`).
2. `02_preprocessing_fe.ipynb`: descomposición de `PassengerId`, `Cabin` y `Name`, imputación lógica (reducción del 38 %–87 % de nulos) y generación de `data/processed/train_fe.csv` y `test_fe.csv` (`fig05`).
3. `03_unsupervised_analysis.ipynb`: reducción dimensional PCA, selección de $k=5$ en K-Means, perfilado de arquetipos y detección de anomalías con Isolation Forest (`fig06`–`fig07`).
4. `04_modeling_optimization.ipynb`: estudio de ablación, comparativa de 7 familias de modelos, `RandomizedSearchCV`, *ensemble* y curvas de aprendizaje (`fig08`–`fig09`).
5. `05_evaluation_error_analysis.ipynb`: evaluación *Out-of-Fold*, matriz de confusión, curvas ROC/PR, *Permutation Importance*, análisis de errores por segmento y generación de `results/submission.csv` (`fig10`–`fig12`).

> **Nota para Windows:** Si se experimenta lentitud con hilos OpenMP al combinar `KMeans` y `HistGradientBoostingClassifier`, definir `OMP_NUM_THREADS=1` antes de lanzar Jupyter.

## Envío opcional a Kaggle

El archivo `results/submission.csv` cumple exactamente el formato requerido por la competición (4 277 filas, columnas `PassengerId,Transported` con booleanos `True`/`False` sin valores nulos) y puede subirse directamente desde la web de Kaggle o con:

```bash
kaggle competitions submit -c spaceship-titanic -f results/submission.csv -m "HistGradientBoosting Tuned + FE + Unsupervised"
```
