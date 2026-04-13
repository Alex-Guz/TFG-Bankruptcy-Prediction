# TFG — Mejora del riesgo de crédito corporativo a través de modelos híbridos contabilidad-mercado y algoritmos de Machine Learning

**Autor:** Alejandro Guzmán  
**Universidad:** Francisco de Vitoria (UFV) — Madrid  
**Grado:** Business Analytics + ADE  
**Curso académico:** 2024-2025

---

## Descripción

Este repositorio contiene el código del Trabajo de Fin de Grado, cuyo objetivo es demostrar si un modelo híbrido contabilidad-mercado implementado con Machine Learning mejora la predicción temprana de quiebra corporativa frente a los modelos tradicionales (Altman Z-Score, Regresión Logística).

El análisis utiliza el dataset de Lombardo et al. (2022) — 78.682 observaciones de 8.971 empresas cotizadas en NYSE y NASDAQ entre 1999 y 2018 — enriquecido con variables macroeconómicas calculadas sobre el S&P 500.

---

## Estructura del repositorio

```
├── Notebook1_Ingenieria_Dato.ipynb    # ETL: construcción del dataset híbrido
├── Notebook2_Analisis_Dato.ipynb      # Modelado, evaluación e interpretabilidad
└── README.md
```

---

## Notebook 1 — Ingeniería del Dato

Construye el dataset híbrido final a partir del dataset contable de Lombardo et al. (2022) y las series históricas del S&P 500.

**Fases del pipeline:**

| Fase | Descripción |
|------|-------------|
| Carga y EDA | Carga del dataset, estadísticos descriptivos de X1-X18, distribución temporal y desbalance de clases |
| Variable objetivo | Reetiquetado de evento puntual: target=1 solo en el año N-1 antes del filing de quiebra |
| Ratios contables | Cálculo de 15 ratios financieros (liquidez, rentabilidad, solvencia, eficiencia/CF) y Altman Z-Score |
| Variables de mercado | Descarga del S&P 500 (yfinance) y cálculo de volatilidad, momentum 3M/6M/12M y max drawdown por año fiscal |
| Merge | Integración temporal de ambas fuentes por año fiscal |
| Limpieza | Partición temporal estricta, imputación por mediana (solo sobre train), recálculo del Z-Score, winsorización p1-99 |
| Exportación | Generación de los 4 CSV del dataset híbrido final |

**Figuras generadas:**
- Fig 1: Distribución temporal y desbalance de clases
- Fig 2: Comparativa de magnitudes absolutas por clase
- Fig 3: Evolución temporal de las variables de mercado (1999-2018)
- Fig 4: Distribución de variables clave por clase tras transformaciones
- Fig 5: Matriz de correlación del dataset híbrido

**Input requerido:** `american_bankruptcy_dataset__2_.csv` (ver sección Dataset)  
**Output:** `hybrid_final.csv`, `hybrid_train.csv`, `hybrid_validation.csv`, `hybrid_test.csv`

---

## Notebook 2 — Análisis del Dato

Carga los 4 CSV generados por el Notebook 1 y ejecuta el análisis completo de modelado, evaluación e interpretabilidad.

**Fases del análisis:**

| Fase | Descripción |
|------|-------------|
| Carga y EDA | Carga del dataset híbrido, re-winsorización del Z-Score a límites económicos [-10, 20] |
| Benchmarks | Altman Z-Score (umbrales originales) y Regresión Logística sobre variables contables |
| Modelos ML | Random Forest y XGBoost en 3 configuraciones: contable (16 features), mercado (5 features) e híbrida (21 features) |
| Evaluación | Tabla comparativa, curvas ROC, estadístico KS del mejor modelo |
| SHAP | Importancia global de variables, contribución por fuente (contable vs. mercado) |

**Figuras generadas:**
- Fig 1: Distribución temporal de quiebras tras el reetiquetado
- Fig 2: Comparativa de métricas para los ocho modelos
- Fig 3: Curvas ROC de todos los modelos
- Fig 4: Curva KS del mejor modelo híbrido (RF Híbrido, KS=0.528)
- Fig 5: Importancia global de variables (SHAP bar plot)
- Fig 7: Contribución por fuente de datos (contable vs. mercado)

**Resultados principales (Test 2015-2018):**

| Modelo | AUC-ROC | Recall | KS |
|--------|---------|--------|----|
| **RF Híbrido ★** | **0.830** | **0.675** | **0.528** |
| RF Contable | 0.800 | 0.410 | — |
| XGBoost Híbrido | 0.790 | 0.386 | — |
| XGBoost Contable | 0.749 | 0.398 | — |
| RF Mercado | 0.645 | 1.000* | — |
| XGBoost Mercado | 0.619 | 0.771 | — |
| Regresión Logística | 0.594 | 0.374 | — |
| Altman Z-Score | 0.542 | 0.639 | — |

*Recall=1.0 indica colapso del modelo (predice quiebra para todas las observaciones)

El análisis SHAP revela que las variables contables explican el **85.4%** del poder predictivo y las variables de mercado el **14.6%** restante.

**Input requerido:** Los 4 CSV generados por el Notebook 1

---

## Requisitos

```bash
pip install pandas numpy matplotlib seaborn yfinance scikit-learn xgboost shap
```

Entorno recomendado: **Google Colab** — los notebooks están diseñados para ejecutarse en Colab e incluyen la instalación automática de dependencias en la primera celda.

---

## Instrucciones de uso

1. Descarga el dataset de Lombardo et al. desde [github.com/sowide/bankruptcy_dataset](https://github.com/sowide/bankruptcy_dataset) → archivo `american_bankruptcy_dataset__2_.csv`
2. Abre **Notebook1_Ingenieria_Dato.ipynb** en Colab, sube el CSV y ejecuta todas las celdas → genera los 4 CSV del dataset híbrido
3. Abre **Notebook2_Analisis_Dato.ipynb** en Colab, sube los 4 CSV y ejecuta todas las celdas → genera todos los resultados y figuras

---

## Dataset

El dataset contable utilizado es de acceso público:

> Lombardo, G., Pellegrino, M., Adosoglou, G., Cagnoni, S., Pardalos, P. M., & Poggi, A. (2022). *Machine learning for bankruptcy prediction in the American stock market: Dataset and benchmarks.* Future Internet, 14(8), 244. [https://doi.org/10.3390/fi14080244](https://doi.org/10.3390/fi14080244)

**Nota:** el archivo `american_bankruptcy_dataset__2_.csv` no está incluido en este repositorio por restricciones de tamaño. Descárgalo directamente desde el [repositorio oficial de los autores](https://github.com/sowide/bankruptcy_dataset).

---

## Referencias principales

- Altman, E. I. (1968). Financial ratios, discriminant analysis and the prediction of corporate bankruptcy. *The Journal of Finance, 23*(4), 589–609.
- Campbell, J. Y., Hilscher, J., & Szilagyi, J. (2008). In search of distress risk. *The Journal of Finance, 63*(6), 2899–2939.
- Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD*, 785–794.
- Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30.*
- Lombardo et al. (2022). Machine learning for bankruptcy prediction in the American stock market. *Future Internet, 14*(8), 244.
