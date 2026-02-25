import pandas as pd

crop = pd.read_csv('../data/raw/Crop_recommendation.csv')
fert = pd.read_csv('../data/raw/Fertilizer_Prediction.csv')
prod = pd.read_csv('../data/raw/crop_production.csv')

print("=== CROP RECOMMENDATION ===")
print("Shape:", crop.shape)
print("Columns:", crop.columns.tolist())
print(crop.head(2))

print("\n=== FERTILIZER PREDICTION ===")
print("Shape:", fert.shape)
print("Columns:", fert.columns.tolist())
print(fert.head(2))

print("\n=== CROP PRODUCTION ===")
print("Shape:", prod.shape)
print("Columns:", prod.columns.tolist())
print(prod.head(2))