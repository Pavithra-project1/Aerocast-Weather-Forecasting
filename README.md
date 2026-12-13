# Aerocast – Air Pollution–Weather Coupled Forecasting System

## Overview
Aerocast is an air pollution monitoring and forecasting project focused on Delhi NCR. It combines weather information, air quality data, and machine learning to understand and forecast air pollution conditions.

## Features
- Real-time weather information
- Air quality monitoring
- 72-hour AQI forecast
- XGBoost-based AQI prediction
- NASA FIRMS fire hotspot monitoring
- Delhi NCR pollution visualization
- Wind-based pollution plume estimation

## Technologies Used
- Python
- Streamlit
- Pandas
- NumPy
- XGBoost
- Plotly
- PyDeck
- Joblib
- Open-Meteo API
- NASA FIRMS API

## Project Structure
```text
Aerocast/
├── app_new.py
├── aerocast_theme.css
├── xgboost_aqi_model.pkl
├── requirements.txt
├── add_fire_data.py
├── check_data.py
├── create_target.py
├── get_air_quality.py
├── get_weather.py
├── merge_data.py
└── train_xgboost.py
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Pavithra-project1/Aerocast-Weather-Forecasting.git
```

2. Navigate to the project folder:
```bash
cd Aerocast-Weather-Forecasting
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the application:
```bash
streamlit run app_new.py
```

## API Configuration
NASA FIRMS API key is required for fire hotspot monitoring.

Configure the key using Streamlit secrets:

```toml
FIRMS_MAP_KEY = "your_api_key"
```

Do not upload API keys or secret files to GitHub.

## Project Goal
To explore the relationship between weather conditions, air pollution, and fire activity through data analysis, machine learning, and interactive visualization.
