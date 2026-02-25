import sys
sys.path.insert(0, 'src')

from preprocess import load_all, prepare_soil_health, prepare_yield, prepare_fertilizer
from train import train_soil_health, train_yield, train_fertilizer
# Load datasets
crop, fert, prod = load_all()

# Train Model 1
print("\n=== MODEL 1: Soil Health ===")
X_tr, X_te, y_tr, y_te, le1 = prepare_soil_health(crop)
train_soil_health(X_tr, y_tr, X_te, y_te, le1)

# Train Model 2
print("\n=== MODEL 2: Yield Prediction ===")
X_tr, X_te, y_tr, y_te, le2 = prepare_yield(crop)
train_yield(X_tr, y_tr, X_te, y_te)

# Train Model 3
print("\n=== MODEL 3: Fertilizer Recommendation ===")
X_tr, X_te, y_tr, y_te, le3 = prepare_fertilizer(fert)
train_fertilizer(X_tr, y_tr, X_te, y_te, le3)

print("\n✅ All models trained and saved to models/")