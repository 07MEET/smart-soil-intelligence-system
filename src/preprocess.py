import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import os

# ── LOAD DATASETS ──────────────────────────────────────────────────────────

def load_all():
    crop = pd.read_csv('data/raw/Crop_recommendation.csv')
    fert = pd.read_csv('data/raw/Fertilizer_Prediction.csv')
    prod = pd.read_csv('data/raw/crop_production.csv')

    crop.columns = crop.columns.str.strip()
    fert.columns = fert.columns.str.strip()
    prod.columns = prod.columns.str.strip()

    return crop, fert, prod


# ── MODEL 1: SOIL HEALTH ───────────────────────────────────────────────────

def prepare_soil_health(crop):
    df = crop.copy()

    print("N range:", df['N'].min(), "-", df['N'].max())
    print("P range:", df['P'].min(), "-", df['P'].max())
    print("K range:", df['K'].min(), "-", df['K'].max())
    print("pH range:", df['ph'].min(), "-", df['ph'].max())

    def classify_soil(row):
        N, P, K, pH = row['N'], row['P'], row['K'], row['ph']
        if N >= 80 and P >= 35 and K >= 35 and 6.0 <= pH <= 7.5:
            return 'Healthy'
        elif N < 40 or P < 15 or K < 15 or pH < 5.5 or pH > 8.5:
            return 'Poor'
        else:
            return 'Moderate'

    df['soil_health'] = df.apply(classify_soil, axis=1)

    print("\nSoil Health Distribution:")
    print(df['soil_health'].value_counts())

    features = ['N', 'P', 'K', 'ph', 'rainfall']
    X = df[features].values
    y = df['soil_health'].values

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    os.makedirs('../models', exist_ok=True)
    joblib.dump(le, '../models/soil_health_label_encoder.joblib')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    print(f"Soil Health — Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, le


# ── MODEL 2: YIELD PREDICTION ──────────────────────────────────────────────

def prepare_yield(crop):
    df = crop.copy()

    # Condition scores normalized between 0 and 1
    df['N_score']        = df['N'] / df['N'].max()
    df['P_score']        = df['P'] / df['P'].max()
    df['K_score']        = df['K'] / df['K'].max()
    df['ph_score']       = 1 - abs(df['ph'] - 6.5) / 3.5
    df['rain_score']     = df['rainfall'] / df['rainfall'].max()
    df['temp_score']     = 1 - abs(df['temperature'] - 25) / 25
    df['humidity_score'] = df['humidity'] / df['humidity'].max()

    # Realistic base yield per crop (tons/hectare) based on ICAR data
    base_yield = {
        'rice': 3.5, 'wheat': 3.2, 'maize': 2.8,
        'sugarcane': 12.0, 'cotton': 1.5, 'jute': 2.5,
        'coffee': 1.2, 'coconut': 8.0, 'papaya': 10.0,
        'orange': 8.0, 'apple': 6.0, 'mango': 7.0,
        'grapes': 9.0, 'watermelon': 11.0, 'muskmelon': 9.0,
        'banana': 13.0, 'pomegranate': 8.0, 'lentil': 1.0,
        'blackgram': 0.8, 'mungbean': 0.9, 'mothbeans': 0.7,
        'pigeonpeas': 1.1, 'kidneybeans': 1.2, 'chickpea': 1.3,
    }

    df['base'] = df['label'].str.lower().map(base_yield).fillna(2.0)

    # Weighted condition score
    condition_score = (
        df['N_score']        * 0.20 +
        df['P_score']        * 0.15 +
        df['K_score']        * 0.15 +
        df['ph_score']       * 0.20 +
        df['rain_score']     * 0.15 +
        df['temp_score']     * 0.10 +
        df['humidity_score'] * 0.05
    )

    # Final yield = base yield scaled by conditions (60% to 120% of base)
    df['yield'] = df['base'] * (0.6 + condition_score * 0.6)

    # Add small noise to prevent memorization
    np.random.seed(42)
    df['yield'] += np.random.normal(0, 0.05, len(df))
    df['yield'] = df['yield'].clip(lower=0.1)

    print(f"Yield range: {df['yield'].min():.2f} - {df['yield'].max():.2f}")
    print(f"Yield mean:  {df['yield'].mean():.2f} tons/hectare")

    # Encode crop label
    le_crop = LabelEncoder()
    df['crop_encoded'] = le_crop.fit_transform(df['label'].str.lower())
    joblib.dump(le_crop, '../models/yield_crop_encoder.joblib')

    features = ['N', 'P', 'K', 'ph', 'rainfall',
                'temperature', 'humidity', 'crop_encoded']
    X = df[features].values
    y = df['yield'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"Yield — Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, le_crop


# ── MODEL 3: FERTILIZER RECOMMENDATION ────────────────────────────────────

def prepare_fertilizer(fert):
    df = fert.copy()

    le_soil = LabelEncoder()
    le_crop = LabelEncoder()

    df['Soil Type'] = le_soil.fit_transform(df['Soil Type'].astype(str))
    df['Crop Type'] = le_crop.fit_transform(df['Crop Type'].astype(str))

    joblib.dump(le_soil, '../models/fert_soil_encoder.joblib')
    joblib.dump(le_crop, '../models/fert_crop_encoder.joblib')

    le_fert = LabelEncoder()
    y = le_fert.fit_transform(df['Fertilizer Name'].astype(str))
    joblib.dump(le_fert, '../models/fert_label_encoder.joblib')

    print("Fertilizer Classes:", list(le_fert.classes_))

    features = ['Nitrogen', 'Potassium', 'Phosphorous',
                'Temparature', 'Humidity', 'Moisture',
                'Soil Type', 'Crop Type']

    X = df[features].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Fertilizer — Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, le_fert


# ── RUN ALL ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    crop, fert, prod = load_all()

    print("\n=== Preparing Soil Health Data ===")
    prepare_soil_health(crop)

    print("\n=== Preparing Yield Data ===")
    prepare_yield(crop)

    print("\n=== Preparing Fertilizer Data ===")
    prepare_fertilizer(fert)

    print("\n✅ Preprocessing complete!")