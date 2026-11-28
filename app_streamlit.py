# =========================================================================================
# APP STREAMLIT - PROYECTO 2: CLASIFICACIÓN (ENAHO 2024 - INEI)
# Predice si un hogar está en situación de pobreza monetaria (1) o no (0)
# -----------------------------------------------------------------------------------------
# En la terminal de VS Code (Ver / Terminal), con el ambiente virtual activado:
#     .\.venv\Scripts\activate
#     streamlit run app_streamlit.py
# =========================================================================================
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

CARPETA = Path(__file__).parent
AUTORES = "Integrantes del grupo"          # <-- Colocar aquí los nombres del grupo

st.set_page_config(page_title="Pobreza del hogar - ENAHO 2024", page_icon="🏠", layout="wide")


# 01 ---------------------------------- Cargar el modelo -----------------------------------
@st.cache_resource
def cargar_modelo():
    return joblib.load(CARPETA / "modelo_pobreza.joblib")


clf = cargar_modelo()

# 02 ------------------- Opciones de los campos (iguales a la base de entrenamiento) -------------
REGIONES = ["Lima Metropolitana", "Costa Norte", "Costa Centro", "Costa Sur", "Sierra Norte",
            "Sierra Centro", "Sierra Sur", "Selva"]
EDUCACION = ["Sin nivel / Inicial", "Primaria", "Secundaria", "Superior no universitaria",
             "Superior universitaria"]
PAREDES = ["Ladrillo o cemento", "Adobe o tapia", "Madera", "Quincha / piedra con barro",
           "Estera / triplay / otro"]
PISO = ["Parquet / losetas / vinílico", "Cemento", "Madera", "Tierra"]
AGUA = ["Red pública dentro de la vivienda", "Red pública fuera de la vivienda",
        "Pilón / cisterna", "Pozo / manantial / río"]
DESAGUE = ["Red pública dentro de la vivienda", "Red pública fuera de la vivienda",
           "Pozo séptico / letrina", "Pozo ciego", "Sin servicio (río / campo abierto)"]
COCINA = ["Gas o electricidad", "Leña / carbón / otro"]

# 03 ------------------------------ Valores iniciales y reseteo -----------------------------
VALORES_INICIALES = {
    "miembros_hogar": 4, "perceptores_ingreso": 2, "habitaciones": 3, "edad_jefe": 45,
    "area": "Urbano", "region": "Lima Metropolitana", "sexo_jefe": "Hombre",
    "educacion_jefe": "Secundaria", "material_paredes": "Ladrillo o cemento",
    "material_piso": "Cemento", "agua": "Red pública dentro de la vivienda",
    "desague": "Red pública dentro de la vivienda", "combustible_cocina": "Gas o electricidad",
    "electricidad": "Sí", "internet": "Sí",
}
for clave, valor in VALORES_INICIALES.items():
    st.session_state.setdefault(clave, valor)


def resetear():
    for clave, valor in VALORES_INICIALES.items():
        st.session_state[clave] = valor
    st.session_state.pop("prediccion", None)


# 04 ------------------------------------- Título -------------------------------------------
st.title("🏠 Predicción de pobreza monetaria del hogar")
st.markdown(
    "Modelo de **clasificación** entrenado con microdatos de la **ENAHO 2024 (INEI)**. "
    "Estima si un hogar es **pobre (1)** o **no pobre (0)** a partir de características "
    "observables de la vivienda, los servicios y el hogar. Completa la **barra lateral** y "
    "presiona **Predecir**.")
st.caption(f"Autores: {AUTORES} · Curso Machine Learning en Producción - Despliegue web (ENEI)")

# 05 ----------------------------- Formulario en la barra lateral ----------------------------
with st.sidebar.form("formulario"):
    st.header("👨‍👩‍👧 Hogar")
    st.slider("Miembros del hogar", min_value=1, max_value=15, key="miembros_hogar")
    st.slider("Miembros que perciben ingresos", min_value=0, max_value=10, key="perceptores_ingreso")
    st.slider("Edad del jefe del hogar", min_value=15, max_value=98, key="edad_jefe")
    st.radio("Sexo del jefe del hogar", ["Hombre", "Mujer"], horizontal=True, key="sexo_jefe")
    st.selectbox("Nivel educativo del jefe", EDUCACION, key="educacion_jefe")

    st.header("📍 Ubicación")
    st.radio("Área", ["Urbano", "Rural"], horizontal=True, key="area")
    st.selectbox("Región (dominio geográfico)", REGIONES, key="region")

    st.header("🧱 Vivienda")
    st.slider("Número de habitaciones", min_value=1, max_value=10, key="habitaciones")
    st.selectbox("Material de las paredes", PAREDES, key="material_paredes")
    st.selectbox("Material del piso", PISO, key="material_piso")

    st.header("🚰 Servicios")
    st.selectbox("Abastecimiento de agua", AGUA, key="agua")
    st.selectbox("Servicio higiénico conectado a", DESAGUE, key="desague")
    st.selectbox("Combustible para cocinar", COCINA, key="combustible_cocina")
    st.radio("¿Tiene electricidad?", ["Sí", "No"], horizontal=True, key="electricidad")
    st.radio("¿Tiene internet (fijo o móvil)?", ["Sí", "No"], horizontal=True, key="internet")

    predecir = st.form_submit_button("Predecir", type="primary", width="stretch")

st.sidebar.button("Resetear", on_click=resetear, width="stretch")

# 06 --------------------------------------- Pestañas ----------------------------------------
tab_pred, tab_modelo, tab_check, tab_etica = st.tabs(
    ["🔮 Predicción", "📊 Sobre el modelo", "✅ Comprobación con VS Code", "⚖️ Ética"])

with tab_pred:
    if predecir:
        if st.session_state["perceptores_ingreso"] > st.session_state["miembros_hogar"]:
            st.error("Los perceptores de ingreso no pueden ser más que los miembros del hogar.")
            st.stop()
        obs = pd.DataFrame({col: [st.session_state[col]] for col in VALORES_INICIALES})
        obs = obs[list(clf.feature_names_in_)]          # mismas columnas y orden del entrenamiento
        st.session_state["prediccion"] = (obs, clf.predict_proba(obs)[0])

    if "prediccion" in st.session_state:
        obs, probabilities_classes = st.session_state["prediccion"]
        class_predicted = int(np.argmax(probabilities_classes))   # clase con mayor probabilidad
        st.write("DataFrame de entradas:")
        st.dataframe(obs, hide_index=True)

        # pobre: 0 = No pobre ; 1 = Pobre
        if class_predicted == 0:
            outcome, estilo = "No pobre (0)", "background-color: lightgreen;"
        else:
            outcome, estilo = "Pobre (1)", "background-color: lightcoral;"
        probabilidad = probabilities_classes[class_predicted]
        st.markdown(
            f"<div style='{estilo} font-size: 26px; padding: 14px; border-radius: 8px; color: black;'>"
            f"La predicción fue de clase <b>'{outcome}'</b> con una probabilidad de "
            f"<b>{probabilidad:.4f}</b></div>", unsafe_allow_html=True)
        st.write("")
        st.write(f"Probabilidad de pobreza (clase 1): **{probabilities_classes[1]:.2%}**")
        st.progress(float(probabilities_classes[1]))
    else:
        st.info("👈 Completa el formulario de la barra lateral y presiona **Predecir**.")

with tab_modelo:
    st.subheader("Selección del mejor modelo")
    st.dataframe(pd.read_csv(CARPETA / "metricas_modelos.csv"), hide_index=True)
    modelo_final = clf.steps[-1][1]
    st.markdown(f"**Modelo desplegado:** `{type(modelo_final).__name__}` dentro de un Pipeline "
                "(StandardScaler para numéricas + OneHotEncoder para categóricas). "
                "Criterio de selección: **AUC en test**; se vigila el **Recall** de la clase pobre.")
    col1, col2 = st.columns(2)
    with col1:
        st.image(str(CARPETA / "importancia_variables.png"),
                 caption="Importancia por permutación (caída del AUC)")
        st.image(str(CARPETA / "curva_roc.png"), caption="Curva ROC (test)")
    with col2:
        st.image(str(CARPETA / "matrices_confusion.png"), caption="Matrices de confusión (test)")

with tab_check:
    st.subheader("Casos de prueba: notebook (VS Code) vs app web")
    st.markdown("Las predicciones del notebook se guardaron en `casos_prueba.csv`. Aquí se "
                "vuelven a calcular con el modelo desplegado: **deben coincidir**.")
    casos = pd.read_csv(CARPETA / "casos_prueba.csv")
    proba_app = clf.predict_proba(casos[list(clf.feature_names_in_)])[:, 1].round(4)
    tabla = casos[["region", "area", "miembros_hogar", "educacion_jefe", "Prediccion", "Prob_1"]].rename(
        columns={"Prediccion": "clase_vscode", "Prob_1": "prob_pobre_vscode"})
    tabla["clase_app"] = clf.predict(casos[list(clf.feature_names_in_)])
    tabla["prob_pobre_app"] = proba_app
    tabla["coinciden"] = np.where((tabla["clase_vscode"] == tabla["clase_app"])
                                  & np.isclose(tabla["prob_pobre_vscode"], proba_app, atol=1e-4),
                                  "✅ Sí", "❌ No")
    st.dataframe(tabla, hide_index=True)

with tab_etica:
    st.subheader("Implicancias éticas")
    st.markdown(
        "- **Errores de exclusión vs inclusión:** un falso negativo deja a un hogar pobre sin "
        "acceso a programas sociales; por eso se prioriza el Recall y el AUC.\n"
        "- **Apoyo, no reemplazo:** es una herramienta de apoyo a la focalización; las decisiones "
        "requieren verificación en campo y revisión humana.\n"
        "- **Sesgo:** variables como sexo del jefe o región deben auditarse por grupo.\n"
        "- **Privacidad:** se usan microdatos públicos y anonimizados del INEI.")

st.markdown("---")
st.caption("Fuente: INEI - Encuesta Nacional de Hogares (ENAHO) 2024, Metodología actualizada.")
