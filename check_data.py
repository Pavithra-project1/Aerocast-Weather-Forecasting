import pandas as pd

df = pd.read_csv("final_training_data.csv")

print("\n===== DATASET INFO =====")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n===== COLUMNS =====")
print(df.columns.tolist())

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== FIRST 5 ROWS =====")
print(df.head())

print("\n===== AQI SUMMARY =====")
print(df["us_aqi"].describe())

print("\n===== FIRE COUNT =====")
print(df["fire_count"].describe())

print("\n✅ DATA CHECK COMPLETE")