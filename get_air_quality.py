import requests
import pandas as pd

url = "https://air-quality-api.open-meteo.com/v1/air-quality"

params = {
    "latitude": 28.6139,
    "longitude": 77.2090,
    "start_date": "2025-01-01",
    "end_date": "2025-12-31",
    "hourly": [
        "pm2_5",
        "pm10",
        "ozone",
        "nitrogen_dioxide",
        "sulphur_dioxide",
        "us_aqi"
    ],
    "timezone": "Asia/Kolkata"
}

print("Downloading Delhi historical air-quality data...")

response = requests.get(
    url,
    params=params,
    timeout=60
)

response.raise_for_status()

data = response.json()

df = pd.DataFrame(data["hourly"])

df.to_csv(
    "delhi_air_quality_2025.csv",
    index=False
)

print("✅ Air-quality dataset downloaded!")
print("Rows:", len(df))
print("Columns:", list(df.columns))
print("Saved as: delhi_air_quality_2025.csv")