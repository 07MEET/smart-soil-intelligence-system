# 🌱 Smart Soil Intelligence System

> AI-powered soil health, crop yield prediction, and fertilizer recommendation system built for Indian agricultural conditions.

---

## 📌 Overview

The **Smart Soil Intelligence System** is a machine learning-based web application that helps Indian farmers make data-driven decisions about their soil, crops, and fertilizers — without requiring any technical knowledge, laboratory visits, or expensive hardware.

Farmers simply enter their soil values (or upload a soil report photo) and instantly receive:
- Soil health classification
- Crop yield prediction
- Fertilizer recommendation

Built using **Python**, **scikit-learn**, and **Streamlit**.

---

## 🚨 The Problem

- Over **60% of Indian farmers** apply fertilizers without soil testing
- **86% are small/marginal farmers** with no access to soil labs
- Excess fertilizer use leads to **soil degradation**, **groundwater contamination**, and **declining crop yields**
- No single free tool combines soil health + yield + fertilizer advisory in one place

---

## ✅ Features

| Feature | Description |
|---|---|
| 🧪 Soil Health Prediction | Classifies soil as Healthy, Moderate, or Poor based on NPK, pH, and rainfall |
| 🌾 Crop Yield Prediction | Predicts expected yield in tons/hectare based on soil and climate conditions |
| 💊 Fertilizer Recommendation | Recommends the most suitable fertilizer type for given soil and crop |
| 📸 AI Image Scanning | Upload a soil report photo — Gemini AI extracts values automatically |

---

## 🤖 ML Models

| Model | Algorithm | Accuracy |
|---|---|---|
| Soil Health Classifier | Random Forest | 98.86% |
| Yield Regressor | Gradient Boosting | R² = 0.9919, MAE = 0.09 tons/ha |
| Fertilizer Classifier | Random Forest | 100% |

All models are wrapped in **sklearn Pipeline** (StandardScaler + model) for consistent inference.

---

## 📁 Project Structure

```
Smart Soil Intelligence System/
├── app/
│   ├── Home.py
│   └── pages/
│       ├── 1_Soil_Health.py
│       ├── 2_Yield_Prediction.py
│       └── 3_Fertilizer_Recommendation.py
├── src/
│   ├── preprocess.py
│   ├── train.py
│   └── check_data.py
├── data/
│   └── raw/              ← place datasets here
├── models/               ← generated after training
├── .env                  ← add your API keys here
├── .gitignore
├── requirements.txt
└── run_training.py
```

---

## 📊 Datasets

Download these datasets and place them inside `data/raw/`:

| Dataset | Source | File Name |
|---|---|---|
| Crop Recommendation | [Kaggle](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) | `Crop_recommendation.csv` |
| Fertilizer Prediction | [Kaggle](https://www.kaggle.com/datasets/gdabhishek/fertilizer-prediction) | `Fertilizer Prediction.csv` |
| Crop Production India | [data.gov.in](https://data.gov.in) | `crop_production.csv` |

---

## ⚙️ Setup & Installation

### Step 1 — Clone the repository
```bash
git clone https://github.com/07MEET/smart-soil-intelligence-system.git
cd smart-soil-intelligence-system
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Add API Keys
Create a `.env` file in the project root:
```
GEMINI_API_KEY=your-gemini-api-key-here
```
Get your free Gemini API key at [aistudio.google.com](https://aistudio.google.com)

### Step 4 — Download datasets
Download the 3 datasets from the links above and place them in `data/raw/`

### Step 5 — Train the models
```bash
python run_training.py
```
This generates all model files in the `models/` folder.

### Step 6 — Run the app
```bash
streamlit run app/Home.py
```
App opens at `http://localhost:8501`

---

## 🖥️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10 |
| ML Library | scikit-learn, XGBoost |
| Web Framework | Streamlit |
| AI Vision | Google Gemini 2.0 Flash |
| Data Processing | pandas, numpy |
| Visualization | matplotlib |
| Model Saving | joblib |
| Environment | python-dotenv |

---

## 🌍 Environmental Impact

- **20-30%** reduction in unnecessary fertilizer use
- Reduced nitrogen and phosphorus runoff into water bodies
- Prevention of soil acidification and long-term degradation
- Estimated **0.4 tonnes CO₂/hectare/year** improvement through healthy soil
- Supports **UN SDG 2** (Zero Hunger), **SDG 6** (Clean Water), **SDG 15** (Life on Land)

---

## 📸 How Image Scanning Works

1. User uploads a photo of their soil test report
2. Image is sent to **Google Gemini Vision API**
3. Gemini reads and extracts N, P, K, pH, rainfall values
4. Values auto-fill the input form
5. User clicks Predict — same prediction as manual entry

Works on printed lab reports, handwritten notes, and scanned documents.

---

## 🔬 TRL Level

**TRL 4 — Lab Validated Prototype**

- ✅ Models trained on real Indian agricultural datasets
- ✅ Web application fully functional in controlled environment
- ⏳ Next: Pilot testing with real farmers (TRL 5-6)

---

## 🚀 Future Scope

- 📍 GPS-based auto-detection of region and climate
- 📱 Mobile PWA for offline field use
- 🗣️ Multi-language support — Hindi, Marathi, Telugu, Tamil
- 🏛️ Integration with Government Soil Health Card Scheme
- 🌐 Real-time weather API for automatic climate inputs
- 📊 Expansion of fertilizer dataset for better generalization

---

## ⚠️ Limitations

- Covers 24 crops and 7 fertilizer types
- Yield model uses ICAR-based simulated data, not live farm records
- Fertilizer model trained on only 99 rows
- Does not account for state-wise regional variations across India

---

## 👥 Team

**Team 1 — NMIMS Shirpur Campus**

Built as part of the **AI & Innovation Sprint**

---

## 📄 License

This project is open-source and built entirely using publicly available datasets and open-source libraries.

---

## 🙏 Acknowledgements

- [ICAR](https://icar.org.in) — Soil nutrient threshold guidelines
- [Kaggle](https://kaggle.com) — Crop recommendation and fertilizer datasets
- [data.gov.in](https://data.gov.in) — Indian crop production dataset
- [scikit-learn](https://scikit-learn.org) — ML framework
- [Streamlit](https://streamlit.io) — Web application framework
- [Google Gemini](https://aistudio.google.com) — Vision AI for image scanning
