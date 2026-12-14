# 🏠 Household monetary poverty prediction — ENAHO 2024 (Peru, INEI)

Classification project from the course **Machine Learning in Production – Web Deployment** (ENEI – INEI, Peru).

**Author:** Andres Wagner Huamani Blas
**Instructor:** Mg. Orlando Advíncula Zeballos
**Live app:** https://enaho-pobreza-hogar.streamlit.app

🇪🇸 Versión en español: [README.es.md](README.es.md)

## Context
INEI measures monetary poverty by comparing a household's per-capita spending with the poverty line. Collecting
detailed spending data is slow and expensive, so social programs need to identify poor households from
**observable characteristics**: housing, services, household composition and the household head's education.
This project uses **ENAHO 2024** (Sumaria, Module 01 and Module 05) to predict whether a household is poor.

- **Target (binary):** `pobre` = 1 if the household is extremely or non-extremely poor, 0 otherwise (about 20% positive)
- **Numeric features:** `miembros_hogar` (household size), `perceptores_ingreso` (income earners),
  `habitaciones` (rooms), `edad_jefe` (head's age)
- **Categorical features:** `area`, `region`, `sexo_jefe`, `educacion_jefe`, `material_paredes`, `material_piso`,
  `agua`, `desague`, `combustible_cocina`, `electricidad`, `internet`
- **Dataset:** 32,020 households

## Modeling
- scikit-learn `Pipeline`: `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) plus the model
- Models compared: **Random Forest Classifier** and **Gradient Boosting Classifier**
- Tuning with `GridSearchCV` using `RepeatedStratifiedKFold` (5 folds × 2 repeats), optimizing **AUC**
- Class imbalance handled with `class_weight="balanced"` (Random Forest) and balanced `sample_weight` (Gradient Boosting)
- Model explanation: **permutation importance** (drop in AUC) on the full pipeline

| Model (test set) | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| **Gradient Boosting** ✅ | **0.735** | **0.413** | **0.776** | **0.539** | **0.834** |
| Random Forest | 0.730 | 0.405 | 0.745 | 0.524 | 0.820 |

Gradient Boosting was selected (`learning_rate=0.1`, `max_depth=3`, `n_estimators=200`). It has the highest test AUC
and recall (it detects 78% of poor households), and it overfits less than Random Forest (AUC 0.852 → 0.834 from
train to test, versus 0.896 → 0.820). The moderate precision is the cost of prioritizing recall: it is better to
include some non-poor households than to exclude poor ones.

**Most important features:** household size (by far, since poverty is measured per capita), the head's education,
region, floor material, cooking fuel, income earners and number of rooms.

## Files
| File | Description |
|---|---|
| `01_entrenamiento_clasificacion.ipynb` | EDA, pipeline, tuning, metrics, feature importance and deployment check |
| `datos_pobreza_enaho2024.csv` | Processed dataset (32,020 households) |
| `modelo_pobreza.joblib` | Best model (full pipeline, about 0.1 MB) |
| `app_streamlit.py` | Streamlit web app |
| `casos_prueba.csv` | Notebook predictions used to verify that the app returns the same results |
| `metricas_modelos.csv`, `importancia_variables.csv` | Model metrics and feature importance |
| `curva_roc.png`, `matrices_confusion.png`, `importancia_variables.png` | Charts |
| `requirements.txt` | Pinned library versions for deployment |

## Run locally
```bash
python -m venv .venv
# Windows: .\.venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app_streamlit.py
```

**Stack:** Python, pandas, NumPy, scikit-learn, joblib, Streamlit.

## Ethical considerations
- **Exclusion vs inclusion errors:** a false negative leaves a poor household **without access** to social programs;
  a false positive spends resources on a non-poor household. That is why recall and AUC are prioritized.
- **Support, not replacement:** the model supports targeting; final decisions need field verification and human review.
- **Bias:** variables such as `sexo_jefe` or `region` can lead to different treatment, so errors should be audited by group.
- **Privacy and transparency:** uses INEI's anonymized microdata, and the features used and their weights are published.

## Data source
INEI – ENAHO 2024, updated methodology: https://proyectos.inei.gob.pe/microdatos/
