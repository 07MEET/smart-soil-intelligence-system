import numpy as np
from sklearn.ensemble import (RandomForestClassifier,
                               GradientBoostingRegressor)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                              r2_score, mean_absolute_error)
import joblib
import json
import os
from datetime import datetime

os.makedirs('../models', exist_ok=True)


# ── MODEL 1: SOIL HEALTH CLASSIFICATION ───────────────────────────────────

def train_soil_health(X_train, y_train, X_test, y_test, le):
    print("\nTraining Soil Health Classifier...")

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        ))
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    joblib.dump(pipe, '../models/soil_health_rf.joblib')
    meta = {
        'trained_on': str(datetime.now()),
        'accuracy': round(acc, 4),
        'features': ['N', 'P', 'K', 'ph', 'rainfall'],
        'classes': list(le.classes_)
    }
    json.dump(meta, open('../models/soil_health_rf_meta.json', 'w'), indent=2)
    print("Soil Health model saved.")
    return pipe


# ── MODEL 2: YIELD PREDICTION REGRESSION ──────────────────────────────────

def train_yield(X_train, y_train, X_test, y_test):
    print("\nTraining Yield Regressor...")

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('reg', GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            random_state=42
        ))
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    r2  = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"R² Score : {r2:.4f}")
    print(f"MAE      : {mae:.4f} tons/hectare")

    joblib.dump(pipe, '../models/yield_rf.joblib')
    meta = {
        'trained_on': str(datetime.now()),
        'r2': round(r2, 4),
        'mae': round(mae, 4),
        'features': ['N', 'P', 'K', 'ph', 'rainfall',
                     'temperature', 'humidity', 'crop_encoded']
    }
    json.dump(meta, open('../models/yield_rf_meta.json', 'w'), indent=2)
    print("Yield model saved.")
    return pipe


# ── MODEL 3: FERTILIZER RECOMMENDATION ────────────────────────────────────

def train_fertilizer(X_train, y_train, X_test, y_test, le):
    print("\nTraining Fertilizer Classifier...")

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        ))
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    joblib.dump(pipe, '../models/fertilizer_rf.joblib')
    meta = {
        'trained_on': str(datetime.now()),
        'accuracy': round(acc, 4),
        'features': ['Nitrogen', 'Potassium', 'Phosphorous',
                     'Temparature', 'Humidity', 'Moisture',
                     'Soil Type', 'Crop Type'],
        'classes': list(le.classes_)
    }
    json.dump(meta, open('../models/fertilizer_rf_meta.json', 'w'), indent=2)
    print("Fertilizer model saved.")
    return pipe