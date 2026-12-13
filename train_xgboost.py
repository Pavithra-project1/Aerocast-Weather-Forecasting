import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("ml_training_data.csv")

df["time"] = pd.to_datetime(df["time"])

# -----------------------------
# Features
# -----------------------------
features = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",
    "pm2_5",
    "pm10",
    "ozone",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "fire_count"
]

target = "target_aqi_24h"

X = df[features]
y = df[target]

# -----------------------------
# Time-based train/test split
# -----------------------------
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# -----------------------------
# XGBoost model
# -----------------------------
model = XGBRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42
)

print("\nTraining XGBoost model...")

model.fit(
    X_train,
    y_train
)

# -----------------------------
# Prediction
# -----------------------------
predictions = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)

print("\n==============================")
print("XGBOOST MODEL RESULTS")
print("==============================")

print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.3f}")

# -----------------------------
# Save model
# -----------------------------
joblib.dump(
    model,
    "xgboost_aqi_model.pkl"
)

print("\n✅ Model trained successfully!")
print("Saved as: xgboost_aqi_model.pkl")