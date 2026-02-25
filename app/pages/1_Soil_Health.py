import streamlit as st
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import pandas as pd
import google.generativeai as genai
import os
from dotenv import load_dotenv
from PIL import Image
import io

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

st.set_page_config(
    page_title='Soil Health Prediction',
    page_icon='🧪',
    layout='wide'
)

@st.cache_resource
def load_model():
    model = joblib.load('models/soil_health_rf.joblib')
    le    = joblib.load('models/soil_health_label_encoder.joblib')
    meta  = json.load(open('models/soil_health_rf_meta.json'))
    return model, le, meta

model, le, meta = load_model()

# ── GEMINI EXTRACTION ──────────────────────────────────────────────────────

def extract_values_from_image(image):
    try:
        gemini = genai.GenerativeModel("gemini-2.0-flash")
        prompt = """This is a soil test report. Extract the following values if present:
        - Nitrogen (N) in kg/ha
        - Phosphorus (P) in kg/ha
        - Potassium (K) in kg/ha
        - pH value
        - Rainfall in mm

        Return ONLY a JSON object in this exact format, nothing else:
        {
            "N": <number or null>,
            "P": <number or null>,
            "K": <number or null>,
            "ph": <number or null>,
            "rainfall": <number or null>
        }

        If a value is not found, set it to null.
        Return only the JSON, no explanation."""

        response = gemini.generate_content([prompt, image])
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        extracted = json.loads(text.strip())
        return extracted, None

    except json.JSONDecodeError:
        return None, "Could not parse values from image. Please enter manually."
    except Exception as e:
        return None, f"Error: {str(e)}"

# ── HEADER ─────────────────────────────────────────────────────────────────

st.title('🧪 Soil Health Prediction')
st.markdown('Enter soil values manually or upload a soil report image to auto-fill.')
st.divider()

# ── IMAGE UPLOAD ───────────────────────────────────────────────────────────

st.subheader('📸 Upload Soil Report Image (Optional)')

uploaded_file = st.file_uploader(
    'Upload a photo or scan of your soil test report',
    type=['jpg', 'jpeg', 'png'],
)

if 'sh_N'        not in st.session_state: st.session_state['sh_N']        = 90
if 'sh_P'        not in st.session_state: st.session_state['sh_P']        = 42
if 'sh_K'        not in st.session_state: st.session_state['sh_K']        = 43
if 'sh_ph'       not in st.session_state: st.session_state['sh_ph']       = 6.5
if 'sh_rainfall' not in st.session_state: st.session_state['sh_rainfall'] = 200

if uploaded_file is not None:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(uploaded_file, caption='Uploaded Report', use_column_width=True)
    with col2:
        if st.button('🤖 Extract Values with AI', use_container_width=True):
            with st.spinner('Gemini AI is reading your soil report...'):
                image = Image.open(io.BytesIO(uploaded_file.read()))
                extracted, error = extract_values_from_image(image)

                if error:
                    st.error(error)
                elif extracted:
                    if extracted.get('N')        is not None: st.session_state['sh_N']        = int(float(extracted['N']))
                    if extracted.get('P')        is not None: st.session_state['sh_P']        = int(float(extracted['P']))
                    if extracted.get('K')        is not None: st.session_state['sh_K']        = int(float(extracted['K']))
                    if extracted.get('ph')       is not None: st.session_state['sh_ph']       = float(extracted['ph'])
                    if extracted.get('rainfall') is not None: st.session_state['sh_rainfall'] = int(float(extracted['rainfall']))

                    st.success('✅ Values extracted! Review and edit below if needed.')
                    c1, c2, c3, c4, c5 = st.columns(5)
                    c1.metric('N',        extracted.get('N',        'Not found'))
                    c2.metric('P',        extracted.get('P',        'Not found'))
                    c3.metric('K',        extracted.get('K',        'Not found'))
                    c4.metric('pH',       extracted.get('ph',       'Not found'))
                    c5.metric('Rainfall', extracted.get('rainfall', 'Not found'))
                else:
                    st.warning('No values found. Please enter manually.')

st.divider()

# ── INPUTS ─────────────────────────────────────────────────────────────────

st.subheader('📥 Soil Parameters')

col1, col2 = st.columns(2)
with col1:
    N        = st.number_input('Nitrogen (N) kg/ha',   min_value=0,   max_value=140,  value=st.session_state['sh_N'])
    P        = st.number_input('Phosphorus (P) kg/ha', min_value=5,   max_value=145,  value=st.session_state['sh_P'])
    K        = st.number_input('Potassium (K) kg/ha',  min_value=5,   max_value=205,  value=st.session_state['sh_K'])
with col2:
    ph       = st.number_input('Soil pH',              min_value=3.5, max_value=9.9,  value=st.session_state['sh_ph'], step=0.1)
    rainfall = st.number_input('Annual Rainfall (mm)', min_value=20,  max_value=3000, value=st.session_state['sh_rainfall'])

st.divider()

# ── PREDICT ────────────────────────────────────────────────────────────────

if st.button('🔍 Predict Soil Health', use_container_width=True):

    X     = np.array([[N, P, K, ph, rainfall]])
    pred  = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    label = le.classes_[pred]
    conf  = round(proba.max() * 100, 2)

    st.divider()
    st.subheader('📊 Prediction Result')

    if label == 'Healthy':
        st.success(f'✅ Soil Health: **{label}**  —  Confidence: {conf}%')
        st.markdown("""
        **What this means:**
        Your soil has good nutrient levels and pH balance.
        It is suitable for most crops without major amendments.
        """)
    elif label == 'Moderate':
        st.warning(f'⚠️ Soil Health: **{label}**  —  Confidence: {conf}%')
        st.markdown("""
        **What this means:**
        Your soil has average nutrient levels.
        Some fertilizer amendments may improve yield.
        """)
    else:
        st.error(f'❌ Soil Health: **{label}**  —  Confidence: {conf}%')
        st.markdown("""
        **What this means:**
        Your soil has poor nutrient levels or pH imbalance.
        Significant soil treatment is recommended before planting.
        """)

    st.divider()

    st.subheader('📈 Class Probabilities')
    col1, col2 = st.columns(2)
    with col1:
        prob_df = pd.DataFrame({
            'Soil Health': le.classes_,
            'Probability': proba
        }).sort_values('Probability', ascending=False)
        st.dataframe(prob_df, use_container_width=True)
    with col2:
        fig, ax = plt.subplots(figsize=(5, 3))
        colors = ['#2ecc71' if c == 'Healthy'
                  else '#f39c12' if c == 'Moderate'
                  else '#e74c3c' for c in le.classes_]
        ax.bar(le.classes_, proba, color=colors)
        ax.set_ylabel('Probability')
        ax.set_title('Soil Health Probabilities')
        ax.set_ylim(0, 1)
        for i, v in enumerate(proba):
            ax.text(i, v + 0.01, f'{v:.2f}', ha='center', fontsize=10)
        st.pyplot(fig)

    st.divider()

    st.subheader('📋 Input Summary')
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric('Nitrogen',   f'{N} kg/ha')
    c2.metric('Phosphorus', f'{P} kg/ha')
    c3.metric('Potassium',  f'{K} kg/ha')
    c4.metric('pH',         f'{ph}')
    c5.metric('Rainfall',   f'{rainfall} mm')

with st.expander('ℹ️ Model Information'):
    st.markdown(f"""
    - **Algorithm:** Random Forest Classifier
    - **Accuracy:** {round(meta['accuracy'] * 100, 2)}%
    - **Features Used:** N, P, K, pH, Rainfall
    - **Output Classes:** Healthy, Moderate, Poor
    - **Trained On:** {meta['trained_on'][:10]}
    """)