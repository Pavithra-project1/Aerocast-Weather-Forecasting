import pandas as pd

df = pd.read_csv("final_training_data.csv")

df["time"] = pd.to_datetime(df["time"])

# Predict AQI 24 hours into the future
df["target_aqi_24h"] = df["us_aqi"].shift(-24)

# Remove rows where future AQI is unavailable
df = df.dropna(subset=["target_aqi_24h"])

df.to_csv(
    "ml_training_data.csv",
    index=False
)

print("✅ 24-hour future AQI target created!")
print("Rows:", len(df))
print("Target: target_aqi_24h")
print("Saved as: ml_training_data.csv")