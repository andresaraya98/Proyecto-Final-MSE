import streamlit as st
import joblib
import pandas as pd

# Configuracion de la pagina
st.set_page_config(
    page_title="Predicción de Abandono de Clientes - Voting Ensemble",
    layout="wide"
)

# Cargar modelo y columnas (se cachea para no recargar en cada interaccion)
@st.cache_resource
def load_model():
    """
    Carga el modelo entrenado y las columnas de features.
    @st.cache_resource hace que esto se ejecute una sola vez.
    """
    model = joblib.load('model_ensemble_top10.pkl')
    feature_columns = joblib.load('feature_columns.pkl')
    return model, feature_columns

# Cargar recursos
model, feature_columns = load_model()

#Diccionario de variables
feature_labels = {
    'dias_activos_mes': 'Días Activos en el Mes',
    'pct_gasto_servicios': '% Gasto en Servicios',
    'recencia_dias': 'Días desde la Última Transacción',
    'pct_gasto_alto_riesgo': '% Gasto en Comercios Alto Riesgo',
    'pct_gasto_esencial': '% Gasto en Comercios Esenciales',
    'trx_totales': 'Transacciones Totales',
    'usa_servicios': 'Usa Servicios Financieros (1=Sí, 0=No)',
    'ticket_minimo': 'Ticket Mínimo',
    'trx_promedio_movil_3m': 'Promedio Móvil de Transacciones (3M)',
    'flag_reactivacion': 'Cliente Reactivado (1=Sí, 0=No)'
}

st.title("Predicción de Abandono de Clientes (Churn)")
st.write("Modelo: Voting Ensemble (Logistic + KNN + Decision Tree)")
st.write("Objetivo: Predecir si el cliente abandonará el próximo mes")

st.divider()

st.subheader("Ingrese los datos del cliente")

# Crear inputs dinámicos según las columnas del modelo
input_data = {}

cols = st.columns(2)

for i, feature in enumerate(feature_columns):
    with cols[i % 2]:
        label = feature_labels.get(feature, feature)

        input_data[feature] = st.number_input(
            label,
            value=0.0,
            step=1.0
        )

st.divider()

# --------------------------------------------------
# PREDICCIÓN
# --------------------------------------------------

if st.button("Predecir Churn", type="primary"):
    
    try:
        input_df = pd.DataFrame([input_data])
        
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]
        
        st.success("Predicción realizada correctamente")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                label="Resultado",
                value="Cliente en Riesgo 🔴" if prediction == 1 else "Cliente Activo 🟢"
            )
        
        with col2:
            st.metric(
                label="Probabilidad de Churn",
                value=f"{probability[1]:.2%}"
            )
        
        with col3:
            st.metric(
                label="Probabilidad de Permanencia",
                value=f"{probability[0]:.2%}"
            )
        
        st.divider()
        st.subheader("Datos ingresados")
        st.dataframe(input_df, use_container_width=True)
        
    except Exception as e:
        st.error(f"Error en la predicción: {str(e)}")

# Footer con informacion del modelo
st.divider()
st.caption("Modelo entrenado con Logistic Regressión - Dataset Fintech")