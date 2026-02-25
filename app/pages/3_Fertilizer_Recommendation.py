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
    page_title='Fertilizer Recommendation',
    page_icon='💊',
    layout='wide'
)

@st.cache_resource
def load_model():
    model    = joblib.load('models/fertilizer_rf.joblib')
    le_soil  = joblib.load('models/fert_soil_encoder.joblib')
    le_crop  = joblib.load('models/fert_crop_encoder.joblib')
    le_fert  = joblib.load('models/fert_label_encoder.joblib')
    meta     = json.load(open('models/fertilizer_rf_meta.json'))
    return model, le_soil, le_crop, le_fert, meta

model, le_soil, le_crop, le_fert, meta = load_model()

FERT_INFO = {
    'Urea':     { 'desc': 'High nitrogen fertilizer (46% N). Best for leafy crops and early growth stages.', 'use': 'Apply before sowing or as top dressing.' },
    'DAP':      { 'desc': 'Diammonium Phosphate (18% N, 46% P). Best for root development.',                 'use': 'Apply at sowing time for best results.' },
    '14-35-14': { 'desc': 'Balanced NPK with high phosphorus. Good for flowering crops.',                    'use': 'Apply during early growth and flowering stage.' },
    '28-28':    { 'desc': 'Equal nitrogen and phosphorus. Good for general crop nutrition.',                  'use': 'Apply as basal dose before planting.' },
    '17-17-17': { 'desc': 'Perfectly balanced NPK fertilizer. Suitable for most crops.',                     'use': 'Apply as basal dose or split application.' },
    '20-20':    { 'desc': 'Equal nitrogen and phosphorus blend. Good for general use.',                       'use': 'Apply before sowing as basal fertilizer.' },
    '10-26-26': { 'desc': 'High phosphorus and potassium. Best for fruiting and root crops.',                 'use': 'Apply during flowering and fruiting stage.' }
}

# ── GEMINI EXTRACTION ──────────────────────────────────────────────────────

def extract_values_from_image(image):
    try:
        gemini = genai.GenerativeModel("gemini-2.0-flash")
        prompt = """This is a soil or fertilizer report. Extract the following values if present:
        - Nitrogen in numeric value
        - Potassium in numeric value
        - Phosphorous in numeric value
        - Temperature in Celsius
        - Humidity in percentage
        - Moisture in percentage
        - Soil Type (Sandy, Loamy, Black, Red, or Clayey)
        - Crop Type name

        Return ONLY a JSON object in this exact format, nothing else:
        {
            "nitrogen": <number or null>,
            "potassium": <number or null>,
            "phosphorous": <number or null>,
            "temperature": <number or null>,
            "humidity": <number or null>,
            "moisture": <number or null>,
            "soil_type": <string or null>,
            "crop_type": <string or null>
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

st.title('💊 Fertilizer Recommendation')
st.markdown('Get the most suitable fertilizer based on your soil and crop conditions.')
st.divider()

# ── IMAGE UPLOAD ───────────────────────────────────────────────────────────

st.subheader('📸 Upload Soil Report Image (Optional)')

uploaded_file = st.file_uploader(
    'Upload a photo or scan of your soil or fertilizer report',
    type=['jpg', 'jpeg', 'png'],
)

defaults = {
    'f_nitrogen': 37, 'f_potassium': 0, 'f_phosphorous': 0,
    'f_temperature': 26, 'f_humidity': 52, 'f_moisture': 38
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

if uploaded_file is not None:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(uploaded_file, caption='Uploaded Report', use_column_width=True)
    with col2:
        if st.button('🤖 Extract Values with AI', use_container_width=True):
            with st.spinner('Gemini AI is reading your report...'):
                image = Image.open(io.BytesIO(uploaded_file.read()))
                extracted, error = extract_values_from_image(image)

                if error:
                    st.error(error)
                elif extracted:
                    if extracted.get('nitrogen')    is not None: st.session_state['f_nitrogen']    = int(float(extracted['nitrogen']))
                    if extracted.get('potassium')   is not None: st.session_state['f_potassium']   = int(float(extracted['potassium']))
                    if extracted.get('phosphorous') is not None: st.session_state['f_phosphorous'] = int(float(extracted['phosphorous']))
                    if extracted.get('temperature') is not None: st.session_state['f_temperature'] = int(float(extracted['temperature']))
                    if extracted.get('humidity')    is not None: st.session_state['f_humidity']    = int(float(extracted['humidity']))
                    if extracted.get('moisture')    is not None: st.session_state['f_moisture']    = int(float(extracted['moisture']))

                    st.success('✅ Values extracted! Review and edit below if needed.')
                    c1, c2, c3 = st.columns(3)
                    c1.metric('Nitrogen',    extracted.get('nitrogen',    'Not found'))
                    c2.metric('Potassium',   extracted.get('potassium',   'Not found'))
                    c3.metric('Phosphorous', extracted.get('phosphorous', 'Not found'))
                    c1.metric('Temperature', extracted.get('temperature', 'Not found'))
                    c2.metric('Humidity',    extracted.get('humidity',    'Not found'))
                    c3.metric('Moisture',    extracted.get('moisture',    'Not found'))
                else:
                    st.warning('No values found. Please enter manually.')

st.divider()

# ── INPUTS ─────────────────────────────────────────────────────────────────

st.subheader('📥 Soil & Crop Parameters')

col1, col2 = st.columns(2)
with col1:
    soil_type   = st.selectbox('Soil Type',        sorted(le_soil.classes_))
    crop_type   = st.selectbox('Crop Type',        sorted(le_crop.classes_))
    nitrogen    = st.number_input('Nitrogen (N)',   min_value=0, max_value=140, value=st.session_state['f_nitrogen'])
    potassium   = st.number_input('Potassium (K)',  min_value=0, max_value=205, value=st.session_state['f_potassium'])
with col2:
    phosphorous = st.number_input('Phosphorous (P)',  min_value=0, max_value=145, value=st.session_state['f_phosphorous'])
    temperature = st.number_input('Temperature (°C)', min_value=0, max_value=50,  value=st.session_state['f_temperature'])
    humidity    = st.number_input('Humidity (%)',      min_value=0, max_value=100, value=st.session_state['f_humidity'])
    moisture    = st.number_input('Moisture (%)',      min_value=0, max_value=100, value=st.session_state['f_moisture'])

st.divider()

# ── PREDICT ────────────────────────────────────────────────────────────────

if st.button('🔍 Recommend Fertilizer', use_container_width=True):

    soil_enc = le_soil.transform([soil_type])[0]
    crop_enc = le_crop.transform([crop_type])[0]

    X = np.array([[nitrogen, potassium, phosphorous,
                   temperature, humidity, moisture,
                   soil_enc, crop_enc]])

    pred  = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    label = le_fert.classes_[pred]
    conf  = round(proba.max() * 100, 2)

    st.divider()
    st.subheader('📊 Recommendation Result')
    st.success(f'💊 Recommended Fertilizer: **{label}**  —  Confidence: {conf}%')

    if label in FERT_INFO:
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"**About {label}:** {FERT_INFO[label]['desc']}")
        with col2:
            st.warning(f"**How to Use:** {FERT_INFO[label]['use']}")

    st.divider()

    st.subheader('📈 All Fertilizer Probabilities')
    col1, col2 = st.columns(2)
    with col1:
        prob_df = pd.DataFrame({
            'Fertilizer': le_fert.classes_,
            'Probability': proba
        }).sort_values('Probability', ascending=False)
        prob_df['Probability'] = prob_df['Probability'].round(4)
        st.dataframe(prob_df, use_container_width=True)
    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = ['#2ecc71' if c == label else '#bdc3c7' for c in le_fert.classes_]
        bars = ax.barh(le_fert.classes_, proba, color=colors)
        ax.set_xlabel('Probability')
        ax.set_title('Fertilizer Recommendation Probabilities')
        ax.set_xlim(0, 1)
        for bar, val in zip(bars, proba):
            ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                    f'{val:.2f}', va='center', fontsize=9)
        st.pyplot(fig)

    st.divider()

    st.subheader('📋 Input Summary')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Soil Type',   soil_type)
    c2.metric('Crop Type',   crop_type)
    c3.metric('Nitrogen',    f'{nitrogen}')
    c4.metric('Phosphorous', f'{phosphorous}')
    c1.metric('Potassium',   f'{potassium}')
    c2.metric('Temperature', f'{temperature} °C')
    c3.metric('Humidity',    f'{humidity} %')
    c4.metric('Moisture',    f'{moisture} %')

with st.expander('📖 Fertilizer Reference Guide'):
    for name, info in FERT_INFO.items():
        st.markdown(f"**{name}** — {info['desc']} *{info['use']}*")
        st.markdown("---")

with st.expander('ℹ️ Model Information'):
    st.markdown(f"""
    - **Algorithm:** Random Forest Classifier
    - **Accuracy:** {round(meta['accuracy'] * 100, 2)}%
    - **Classes:** {', '.join(meta['classes'])}
    - **Features Used:** N, P, K, Temperature, Humidity, Moisture, Soil Type, Crop Type
    - **Trained On:** {meta['trained_on'][:10]}
    """)