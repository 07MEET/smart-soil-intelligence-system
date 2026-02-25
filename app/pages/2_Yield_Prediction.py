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
    page_title='Crop Yield Prediction',
    page_icon='🌾',
    layout='wide'
)

@st.cache_resource
def load_model():
    model   = joblib.load('models/yield_rf.joblib')
    le_crop = joblib.load('models/yield_crop_encoder.joblib')
    meta    = json.load(open('models/yield_rf_meta.json'))
    return model, le_crop, meta

model, le_crop, meta = load_model()

CROPS = [
    'apple', 'banana', 'blackgram', 'chickpea', 'coconut',
    'coffee', 'cotton', 'grapes', 'jute', 'kidneybeans',
    'lentil', 'maize', 'mango', 'mothbeans', 'mungbean',
    'muskmelon', 'orange', 'papaya', 'pigeonpeas', 'pomegranate',
    'rice', 'sugarcane', 'watermelon', 'wheat'
]

# ── GEMINI EXTRACTION ──────────────────────────────────────────────────────

def extract_values_from_image(image):
    try:
        gemini = genai.GenerativeModel("gemini-2.0-flash")
        prompt = """This is a soil or crop report. Extract the following values if present:
        - Nitrogen (N) in kg/ha
        - Phosphorus (P) in kg/ha
        - Potassium (K) in kg/ha
        - pH value
        - Rainfall in mm
        - Temperature in Celsius
        - Humidity in percentage
        - Crop name

        Return ONLY a JSON object in this exact format, nothing else:
        {
            "N": <number or null>,
            "P": <number or null>,
            "K": <number or null>,
            "ph": <number or null>,
            "rainfall": <number or null>,
            "temperature": <number or null>,
            "humidity": <number or null>,
            "crop": <string or null>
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

st.title('🌾 Crop Yield Prediction')
st.markdown('Predict expected crop yield in tons per hectare based on soil and climate conditions.')
st.divider()

# ── IMAGE UPLOAD ───────────────────────────────────────────────────────────

st.subheader('📸 Upload Soil/Crop Report Image (Optional)')

uploaded_file = st.file_uploader(
    'Upload a photo or scan of your soil or crop report',
    type=['jpg', 'jpeg', 'png'],
)

defaults = {
    'y_N': 90, 'y_P': 42, 'y_K': 43,
    'y_ph': 6.5, 'y_rainfall': 200,
    'y_temperature': 25, 'y_humidity': 71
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
                    if extracted.get('N')           is not None: st.session_state['y_N']           = int(float(extracted['N']))
                    if extracted.get('P')           is not None: st.session_state['y_P']           = int(float(extracted['P']))
                    if extracted.get('K')           is not None: st.session_state['y_K']           = int(float(extracted['K']))
                    if extracted.get('ph')          is not None: st.session_state['y_ph']          = float(extracted['ph'])
                    if extracted.get('rainfall')    is not None: st.session_state['y_rainfall']    = int(float(extracted['rainfall']))
                    if extracted.get('temperature') is not None: st.session_state['y_temperature'] = int(float(extracted['temperature']))
                    if extracted.get('humidity')    is not None: st.session_state['y_humidity']    = int(float(extracted['humidity']))

                    st.success('✅ Values extracted! Review and edit below if needed.')
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric('N',           extracted.get('N',           'Not found'))
                    c2.metric('P',           extracted.get('P',           'Not found'))
                    c3.metric('K',           extracted.get('K',           'Not found'))
                    c4.metric('pH',          extracted.get('ph',          'Not found'))
                    c1.metric('Rainfall',    extracted.get('rainfall',    'Not found'))
                    c2.metric('Temperature', extracted.get('temperature', 'Not found'))
                    c3.metric('Humidity',    extracted.get('humidity',    'Not found'))
                    c4.metric('Crop',        extracted.get('crop',        'Not found'))
                else:
                    st.warning('No values found. Please enter manually.')

st.divider()

# ── INPUTS ─────────────────────────────────────────────────────────────────

st.subheader('📥 Crop & Soil Parameters')

col1, col2 = st.columns(2)
with col1:
    crop        = st.selectbox('Crop Type', sorted(CROPS))
    N           = st.number_input('Nitrogen (N) kg/ha',   min_value=0,   max_value=140,  value=st.session_state['y_N'])
    P           = st.number_input('Phosphorus (P) kg/ha', min_value=5,   max_value=145,  value=st.session_state['y_P'])
    K           = st.number_input('Potassium (K) kg/ha',  min_value=5,   max_value=205,  value=st.session_state['y_K'])
with col2:
    ph          = st.number_input('Soil pH',              min_value=3.5, max_value=9.9,  value=st.session_state['y_ph'], step=0.1)
    rainfall    = st.number_input('Annual Rainfall (mm)', min_value=20,  max_value=3000, value=st.session_state['y_rainfall'])
    temperature = st.number_input('Temperature (°C)',     min_value=5,   max_value=50,   value=st.session_state['y_temperature'])
    humidity    = st.number_input('Humidity (%)',         min_value=10,  max_value=100,  value=st.session_state['y_humidity'])

st.divider()

# ── PREDICT ────────────────────────────────────────────────────────────────

if st.button('🔍 Predict Yield', use_container_width=True):

    crop_encoded = le_crop.transform([crop])[0]
    X    = np.array([[N, P, K, ph, rainfall, temperature, humidity, crop_encoded]])
    pred = round(model.predict(X)[0], 2)

    st.divider()
    st.subheader('📊 Prediction Result')
    st.metric('🌾 Predicted Yield', f'{pred} tons/ha')

    if pred >= 8:
        st.success(f'✅ **Excellent yield expected!** {pred} tons/hectare is above average.')
    elif pred >= 4:
        st.info(f'ℹ️ **Good yield expected.** {pred} tons/hectare is a healthy output.')
    elif pred >= 2:
        st.warning(f'⚠️ **Moderate yield expected.** {pred} tons/hectare — consider improving soil.')
    else:
        st.error(f'❌ **Low yield expected.** {pred} tons/hectare — soil needs improvement.')

    st.divider()

    st.subheader('📈 Your Yield vs Average Yields')
    base_yields = {
        'apple': 6.0, 'banana': 13.0, 'blackgram': 0.8,
        'chickpea': 1.3, 'coconut': 8.0, 'coffee': 1.2,
        'cotton': 1.5, 'grapes': 9.0, 'jute': 2.5,
        'kidneybeans': 1.2, 'lentil': 1.0, 'maize': 2.8,
        'mango': 7.0, 'mothbeans': 0.7, 'mungbean': 0.9,
        'muskmelon': 9.0, 'orange': 8.0, 'papaya': 10.0,
        'pigeonpeas': 1.1, 'pomegranate': 8.0, 'rice': 3.5,
        'sugarcane': 12.0, 'watermelon': 11.0, 'wheat': 3.2
    }

    avg      = base_yields.get(crop, 2.0)
    diff     = round(pred - avg, 2)
    diff_pct = round((diff / avg) * 100, 1)

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(5, 4))
        bars = ax.bar(
            ['Average Yield', 'Your Predicted Yield'],
            [avg, pred],
            color=['#3498db', '#2ecc71' if pred >= avg else '#e74c3c'],
            width=0.4
        )
        ax.set_ylabel('Yield (tons/hectare)')
        ax.set_title(f'{crop.capitalize()} — Yield Comparison')
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                f'{bar.get_height():.2f}',
                ha='center', fontsize=11, fontweight='bold'
            )
        ax.set_ylim(0, max(avg, pred) * 1.3)
        st.pyplot(fig)
    with col2:
        st.markdown('#### Yield Analysis')
        st.markdown(f'- **Crop:** {crop.capitalize()}')
        st.markdown(f'- **Predicted Yield:** {pred} tons/ha')
        st.markdown(f'- **Average Yield:** {avg} tons/ha')
        if diff >= 0:
            st.markdown(f'- **Difference:** +{diff} tons/ha (+{diff_pct}%) above average')
        else:
            st.markdown(f'- **Difference:** {diff} tons/ha ({diff_pct}%) below average')

    st.divider()

    st.subheader('📋 Input Summary')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Nitrogen',    f'{N} kg/ha')
    c2.metric('Phosphorus',  f'{P} kg/ha')
    c3.metric('Potassium',   f'{K} kg/ha')
    c4.metric('pH',          f'{ph}')
    c1.metric('Rainfall',    f'{rainfall} mm')
    c2.metric('Temperature', f'{temperature} °C')
    c3.metric('Humidity',    f'{humidity} %')
    c4.metric('Crop',        crop.capitalize())

with st.expander('ℹ️ Model Information'):
    st.markdown(f"""
    - **Algorithm:** Gradient Boosting Regressor
    - **R² Score:** {meta['r2']}
    - **MAE:** {meta['mae']} tons/hectare
    - **Features Used:** N, P, K, pH, Rainfall, Temperature, Humidity, Crop Type
    - **Trained On:** {meta['trained_on'][:10]}
    """)