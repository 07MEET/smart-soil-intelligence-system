import streamlit as st
import json
import os

st.set_page_config(
    page_title='Smart Soil Intelligence System',
    page_icon='🌱',
    layout='wide'
)

# ── HEADER ─────────────────────────────────────────────────────────────────

st.title('🌱 Smart Soil Intelligence System')
st.markdown('### AI-powered agricultural advisory for Indian farming conditions')
st.divider()

# ── ABOUT ──────────────────────────────────────────────────────────────────

st.markdown("""
This system uses Machine Learning to help Indian farmers make better decisions
about their soil, crops, and fertilizers. Built using Random Forest and
Gradient Boosting models trained on real Indian agricultural data.
""")

st.divider()

# ── FEATURE CARDS ──────────────────────────────────────────────────────────

st.subheader('What can this system do?')
col1, col2, col3 = st.columns(3)

with col1:
    st.info("""
    🧪 **Soil Health Prediction**

    Enter your soil's Nitrogen, Phosphorus,
    Potassium, pH and rainfall values to
    classify your soil as:
    - ✅ Healthy
    - ⚠️ Moderate
    - ❌ Poor
    """)

with col2:
    st.success("""
    🌾 **Crop Yield Prediction**

    Predict the expected crop yield in
    tons per hectare based on your soil
    conditions and crop type.

    Helps plan harvest and storage.
    """)

with col3:
    st.warning("""
    💊 **Fertilizer Recommendation**

    Get the most suitable fertilizer
    for your soil type and crop based
    on nutrient levels.

    Reduces cost and overuse.
    """)

st.divider()

# ── MODEL PERFORMANCE ──────────────────────────────────────────────────────

st.subheader('📊 Model Performance Summary')

col1, col2, col3 = st.columns(3)

# Soil Health
with col1:
    try:
        meta = json.load(open('models/soil_health_rf_meta.json'))
        st.metric(
            label='🧪 Soil Health Classifier',
            value=f"{round(meta['accuracy'] * 100, 2)}%",
            delta='Accuracy'
        )
        st.caption(f"Algorithm: Random Forest")
        st.caption(f"Trained: {meta['trained_on'][:10]}")
    except FileNotFoundError:
        st.warning('Soil Health model not found')

# Yield
with col2:
    try:
        meta = json.load(open('models/yield_rf_meta.json'))
        st.metric(
            label='🌾 Yield Regressor',
            value=f"{meta['r2']}",
            delta='R² Score'
        )
        st.caption(f"MAE: {meta['mae']} tons/hectare")
        st.caption(f"Algorithm: Gradient Boosting")
        st.caption(f"Trained: {meta['trained_on'][:10]}")
    except FileNotFoundError:
        st.warning('Yield model not found')

# Fertilizer
with col3:
    try:
        meta = json.load(open('models/fertilizer_rf_meta.json'))
        st.metric(
            label='💊 Fertilizer Classifier',
            value=f"{round(meta['accuracy'] * 100, 2)}%",
            delta='Accuracy'
        )
        st.caption(f"Algorithm: Random Forest")
        st.caption(f"Trained: {meta['trained_on'][:10]}")
    except FileNotFoundError:
        st.warning('Fertilizer model not found')

st.divider()

# ── DATASET INFO ───────────────────────────────────────────────────────────

st.subheader('📁 Datasets Used')

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    **Crop Recommendation Dataset**
    - Source: Kaggle
    - Rows: 2200
    - Features: N, P, K, pH, rainfall,
    temperature, humidity, crop label
    - Used for: Soil Health + Yield
    """)

with col2:
    st.markdown("""
    **Fertilizer Prediction Dataset**
    - Source: Kaggle
    - Rows: 99
    - Features: Soil Type, Crop Type,
    N, P, K, Temperature, Humidity
    - Used for: Fertilizer Recommendation
    """)

with col3:
    st.markdown("""
    **Crop Production Dataset**
    - Source: data.gov.in
    - Rows: 345336
    - Features: State, Crop, Area,
    Production, Yield
    - Used for: Yield base values
    """)

st.divider()

# ── FOOTER ─────────────────────────────────────────────────────────────────

st.markdown("""
<div style='text-align: center; color: gray;'>
Smart Soil Intelligence System &nbsp;|&nbsp;
Built with Python, scikit-learn & Streamlit &nbsp;|&nbsp;
Indian Agricultural Conditions
</div>
""", unsafe_allow_html=True)