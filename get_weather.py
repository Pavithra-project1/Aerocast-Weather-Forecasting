import requests
import pandas as pd

url = "https://archive-api.open-meteo.com/v1/archive"

params = {
    "latitude": 28.6139,
    "longitude": 77.2090,
    "start_date": "2025-01-01",
    "end_date": "2025-12-31",
    "hourly": [
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "wind_direction_10m",
        "boundary_layer_height"
    ],
    "wind_speed_unit": "ms",
    "timezone": "Asia/Kolkata"
}

print("Downloading Delhi historical weather data...")

response = requests.get(
    url,
    params=params,
    timeout=60
)

response.raise_for_status()

data = response.json()

df = pd.DataFrame(data["hourly"])

df.to_csv(
    "delhi_weather_2025.csv",
    index=False
)

print("✅ Weather dataset downloaded!")
print("Rows:", len(df))
print("Columns:", list(df.columns))
print("Saved as: delhi_weather_2025.csv")