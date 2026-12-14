# 🏠 Predicción de pobreza monetaria del hogar — ENAHO 2024 (INEI)

Proyecto 2 (Clasificación) del curso **Machine Learning en producción - Despliegue web** (ENEI - INEI).

**Autor:** ANDRES WAGNER HUAMANI BLAS  
**Docente:** Mg. Orlando Advíncula Zeballos  
**App web:** https://enaho-pobreza-hogar.streamlit.app

## Contexto
La pobreza monetaria se mide con el gasto del hogar, que es costoso de levantar. Los programas sociales necesitan
identificar hogares pobres con **características observables** (vivienda, servicios, composición del hogar y educación
del jefe). Con la **ENAHO 2024** (Sumaria, módulo 01 y módulo 05) se predice si un hogar es pobre.

- **Target (dicotómico):** `pobre` = 1 si POBREZA ∈ {pobre extremo, pobre no extremo}; 0 si no pobre (≈ 20 % pobres)
- **Numéricas:** `miembros_hogar`, `perceptores_ingreso`, `habitaciones`, `edad_jefe`
- **Categóricas:** `area`, `region`, `sexo_jefe`, `educacion_jefe`, `material_paredes`, `material_piso`, `agua`,
  `desague`, `combustible_cocina`, `electricidad`, `internet`

## Modelado
Pipeline de scikit-learn: `ColumnTransformer` (StandardScaler + OneHotEncoder) + modelo, con tuning por `GridSearchCV`
(`RepeatedStratifiedKFold` 5×2, métrica AUC). El desbalance se trata con `class_weight='balanced'` (RF) y pesos
balanceados (GB).

| Modelo (Test) | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| **Gradient Boosting** ✅ | **0.735** | **0.413** | **0.776** | **0.539** | **0.834** |
| Random Forest | 0.730 | 0.405 | 0.745 | 0.524 | 0.820 |

Variables más importantes: miembros del hogar, educación del jefe, región y material del piso.

## Archivos
| Archivo | Descripción |
|---|---|
| `01_entrenamiento_clasificacion.ipynb` | Exploración, pipeline, tuning, métricas, importancia y comprobación |
| `datos_pobreza_enaho2024.csv` | Base procesada (32 020 hogares) |
| `modelo_pobreza.joblib` | Mejor modelo (Pipeline completo) |
| `app_streamlit.py` | Aplicación web |
| `casos_prueba.csv` | Predicciones del notebook para comprobar la app |
| `requirements.txt` | Librerías con versiones fijas para el despliegue |

## Ejecutar localmente (VS Code)
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app_streamlit.py
```

Fuente: INEI – ENAHO 2024, Metodología actualizada (https://proyectos.inei.gob.pe/microdatos/).
