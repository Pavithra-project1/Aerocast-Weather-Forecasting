import pandas as pd

print("Loading datasets...")

weather = pd.read_csv("delhi_weather_2025.csv")
air = pd.read_csv("delhi_air_quality_2025.csv")

weather["time"] = pd.to_datetime(weather["time"])
air["time"] = pd.to_datetime(air["time"])

merged = pd.merge(
    weather,
    air,
    on="time",
    how="inner"
)

merged = merged.dropna()

merged.to_csv(
    "delhi_training_data.csv",
    index=False
)

print("✅ Datasets merged successfully!")
print("Rows:", len(merged))
print("Columns:", list(merged.columns))
print("Saved as: delhi_training_data.csv")