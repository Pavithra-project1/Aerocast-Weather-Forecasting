import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.express as px
import pydeck as pdk
import joblib
import math
from pathlib import Path

# =========================================================
# AEROCAST - PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AEROCAST",
    layout="wide"
)

# =========================================================
# PROFESSIONAL DASHBOARD CSS
# =========================================================

css_path = Path(__file__).parent / "aerocast_theme.css"

if css_path.exists():
    st.markdown(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )

# =========================================================
# AEROCAST TITLE
# =========================================================

st.title("AEROCAST")

st.subheader(
    "Air Pollution–Weather Coupled Forecasting System"
)

st.caption(
    "Delhi NCR | 72-Hour AQI Forecast | "
    "Integrated Weather, Air Quality, Satellite Monitoring "
    "and Machine Learning"
)

# =========================================================
# LOCATIONS
# =========================================================

locations = {
    "Delhi": (28.6139, 77.2090),
    "Noida": (28.5355, 77.3910),
    "Gurugram": (28.4595, 77.0266),
    "Ghaziabad": (28.6692, 77.4538),
    "Faridabad": (28.4089, 77.3178)
}

# =========================================================
# FIRE REGIONS
# =========================================================

punjab_bbox = "73.8,29.5,77.0,32.6"
haryana_bbox = "74.3,27.6,77.6,30.9"

# =========================================================
# AQI RISK
# =========================================================

def get_risk(aqi):

    if aqi <= 50:
        return "Good"

    elif aqi <= 100:
        return "Moderate"

    elif aqi <= 200:
        return "High"

    elif aqi <= 300:
        return "Very High"

    else:
        return "Severe"


def risk_color(risk):

    colors = {
        "Good": [0, 180, 80, 210],
        "Moderate": [255, 210, 0, 210],
        "High": [255, 140, 0, 220],
        "Very High": [255, 40, 40, 230],
        "Severe": [150, 0, 180, 235]
    }

    return colors.get(risk, [100, 100, 100, 200])


# =========================================================
# LIVE WEATHER + AIR QUALITY
# =========================================================

@st.cache_data(ttl=900)
def get_live_data(location):

    lat, lon = locations[location]

    weather_url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,"
        "wind_speed_10m,wind_direction_10m"
        "&hourly=boundary_layer_height"
        "&forecast_days=3"
        "&timezone=auto"
    )

    air_url = (
        "https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={lat}&longitude={lon}"
        "&current=pm2_5,pm10,ozone,nitrogen_dioxide,"
        "sulphur_dioxide,us_aqi"
        "&hourly=us_aqi"
        "&forecast_days=3"
        "&timezone=auto"
    )

    weather_response = requests.get(
        weather_url,
        timeout=15
    )

    air_response = requests.get(
        air_url,
        timeout=15
    )

    weather_response.raise_for_status()
    air_response.raise_for_status()

    return weather_response.json(), air_response.json()


# =========================================================
# NASA FIRMS FIRE DATA
# =========================================================

@st.cache_data(ttl=900)
def get_fire_data():

    map_key = st.secrets.get(
        "FIRMS_MAP_KEY",
        ""
    )

    if not map_key:
        return pd.DataFrame()

    regions = {
        "Punjab Region": punjab_bbox,
        "Haryana Region": haryana_bbox
    }

    all_fire_data = []

    for region_name, bbox in regions.items():

        url = (
            "https://firms.modaps.eosdis.nasa.gov/"
            "api/area/csv/"
            f"{map_key}/VIIRS_NOAA21_NRT/"
            f"{bbox}/3"
        )

        try:

            response = requests.get(
                url,
                timeout=30
            )

            response.raise_for_status()

            from io import StringIO

            df = pd.read_csv(
                StringIO(response.text)
            )

            if not df.empty:

                df["Region"] = region_name
                all_fire_data.append(df)

        except Exception:
            continue

    if not all_fire_data:
        return pd.DataFrame()

    fire_df = pd.concat(
        all_fire_data,
        ignore_index=True
    )

    fire_df = fire_df.drop_duplicates(
        subset=[
            "latitude",
            "longitude",
            "acq_date",
            "acq_time"
        ]
    )

    return fire_df


# =========================================================
# XGBOOST MODEL
# =========================================================

@st.cache_resource
def load_model():

    model_path = Path(__file__).parent / "xgboost_aqi_model.pkl"

    try:
        return joblib.load(model_path)

    except Exception as e:
        st.error(f"XGBoost model loading error: {e}")
        return None


model = load_model()


# =========================================================
# LOCATION SELECTION
# =========================================================

st.header("Data Collection")

location = st.selectbox(
    "Select Delhi NCR Location",
    list(locations.keys())
)

latitude, longitude = locations[location]

st.info(
    f"Selected Location: **{location}** | "
    f"Latitude: {latitude} | Longitude: {longitude}"
)


# =========================================================
# GET DATA
# =========================================================

try:

    weather, air = get_live_data(location)

except Exception:

    st.error(
        "Unable to fetch live weather and air-quality data."
    )

    st.stop()


current_weather = weather["current"]
current_air = air["current"]


# =========================================================
# CURRENT VALUES
# =========================================================

temperature = current_weather["temperature_2m"]
humidity = current_weather["relative_humidity_2m"]
wind_speed = current_weather["wind_speed_10m"]
wind_direction = current_weather["wind_direction_10m"]

pm25 = current_air["pm2_5"]
pm10 = current_air["pm10"]
ozone = current_air["ozone"]
no2 = current_air["nitrogen_dioxide"]
so2 = current_air["sulphur_dioxide"]
current_aqi = current_air["us_aqi"]


# =========================================================
# DATA PROCESSING
# =========================================================

st.header("Data Processing & Integration")

d1, d2, d3, d4 = st.columns(4)

d1.metric("Weather Data", "Live")
d2.metric("Air Quality Data", "Live")
d3.metric("Satellite Data", "FIRMS")
d4.metric("ML Model", "XGBoost")

st.success(
    "Weather, air-quality and satellite fire information "
    "are integrated for analysis."
)


# =========================================================
# WEATHER–POLLUTION INTERACTION
# =========================================================

st.header("Weather–Pollution Interaction")

w1, w2, w3, w4 = st.columns(4)

w1.metric(
    "Temperature",
    f"{temperature:.1f} °C"
)

w2.metric(
    "Humidity",
    f"{humidity:.0f} %"
)

w3.metric(
    "Wind Speed",
    f"{wind_speed:.1f} m/s"
)

w4.metric(
    "Wind Direction",
    f"{wind_direction:.0f}°"
)

a1, a2, a3, a4 = st.columns(4)

a1.metric(
    "PM2.5",
    f"{pm25:.1f} µg/m³"
)

a2.metric(
    "PM10",
    f"{pm10:.1f} µg/m³"
)

a3.metric(
    "NO2",
    f"{no2:.1f} µg/m³"
)

a4.metric(
    "Current AQI",
    f"{current_aqi:.0f}"
)


# =========================================================
# PBL + INVERSION
# =========================================================

st.header("Inversion & PBL Analysis")

pbl_data = weather["hourly"]["boundary_layer_height"]

pbl_values = [
    value for value in pbl_data
    if value is not None
]

if pbl_values:
    pbl_height = pbl_values[0]
else:
    pbl_height = 0


if wind_speed < 2:
    dispersion = "Very Low"

elif wind_speed < 4:
    dispersion = "Low"

else:
    dispersion = "Moderate / Good"


if pbl_height < 500 and wind_speed < 3:
    inversion = "Potentially Strong"

elif pbl_height < 800:
    inversion = "Potentially Moderate"

else:
    inversion = "Weak / Uncertain"


p1, p2, p3 = st.columns(3)

p1.metric(
    "PBL Height",
    f"{pbl_height:.0f} m"
)

p2.metric(
    "Pollution Dispersion",
    dispersion
)

p3.metric(
    "Inversion Condition",
    inversion
)


if pbl_height < 500:

    st.warning(
        "Low PBL height may trap pollutants near the ground."
    )

else:

    st.info(
        "Higher PBL height generally supports better vertical dispersion."
    )


# =========================================================
# FIRE MONITORING
# =========================================================

st.header("Regional Fire / Stubble Monitoring")

fire_df = get_fire_data()


if not fire_df.empty:

    total_fires = len(fire_df)

    punjab_fires = len(
        fire_df[
            fire_df["Region"] == "Punjab Region"
        ]
    )

    haryana_fires = len(
        fire_df[
            fire_df["Region"] == "Haryana Region"
        ]
    )

    f1, f2, f3 = st.columns(3)

    f1.metric(
        "Total Fire Hotspots",
        total_fires
    )

    f2.metric(
        "Punjab",
        punjab_fires
    )

    f3.metric(
        "Haryana",
        haryana_fires
    )

    st.success(
        "Satellite-detected fire hotspots are available."
    )

    st.caption(
        "NASA FIRMS hotspots indicate satellite-detected thermal anomalies. "
        "A hotspot is not automatically classified as stubble burning."
    )

else:

    total_fires = 0

    st.warning(
        "No recent FIRMS hotspots were returned."
    )


# =========================================================
# PLUME TRACKING
# =========================================================

st.header("Predicted Pollutant Plume Movement")

transport_direction = (
    wind_direction + 180
) % 360


if 337.5 <= transport_direction or transport_direction < 22.5:
    direction_name = "North"

elif transport_direction < 67.5:
    direction_name = "North-East"

elif transport_direction < 112.5:
    direction_name = "East"

elif transport_direction < 157.5:
    direction_name = "South-East"

elif transport_direction < 202.5:
    direction_name = "South"

elif transport_direction < 247.5:
    direction_name = "South-West"

elif transport_direction < 292.5:
    direction_name = "West"

else:
    direction_name = "North-West"


transport_distance = round(
    max(5, min(wind_speed * 8, 100)),
    1
)


pl1, pl2, pl3 = st.columns(3)

pl1.metric(
    "Wind Direction",
    f"{wind_direction:.0f}°"
)

pl2.metric(
    "Transport Direction",
    f"{transport_direction:.0f}°"
)

pl3.metric(
    "Estimated Distance",
    f"{transport_distance:.0f} km"
)


st.info(
    f"Estimated pollutant transport direction: "
    f"**{direction_name}**"
)

st.caption(
    "Prototype wind-based plume estimation using current wind "
    "conditions. It is not a full WRF-Chem atmospheric dispersion simulation."
)


# =========================================================
# POLLUTION IMPACT SCORE
# =========================================================

st.header("Pollution Impact Score")

aqi_score = min(
    float(current_aqi) / 300 * 50,
    50
)

if pbl_height <= 300:
    pbl_score = 20

elif pbl_height <= 500:
    pbl_score = 15

elif pbl_height <= 800:
    pbl_score = 10

else:
    pbl_score = 5


if wind_speed < 2:
    wind_score = 15

elif wind_speed < 4:
    wind_score = 10

elif wind_speed < 6:
    wind_score = 5

else:
    wind_score = 2


fire_score = min(
    total_fires / 100 * 15,
    15
)


pollution_impact_score = round(
    aqi_score +
    pbl_score +
    wind_score +
    fire_score,
    1
)


if pollution_impact_score <= 25:
    impact_level = "Low"

elif pollution_impact_score <= 50:
    impact_level = "Moderate"

elif pollution_impact_score <= 75:
    impact_level = "High"

else:
    impact_level = "Very High"


s1, s2, s3 = st.columns(3)

s1.metric(
    "Pollution Impact Score",
    f"{pollution_impact_score:.1f} / 100"
)

s2.metric(
    "Impact Level",
    impact_level
)

s3.metric(
    "Regional Fire Influence",
    f"{fire_score:.1f} / 15"
)


st.caption(
    "The Pollution Impact Score combines current AQI severity, "
    "PBL conditions, wind conditions and regional fire influence "
    "to support location-wise pollution risk prioritization."
)


# =========================================================
# XGBOOST 24 HOUR PREDICTION
# =========================================================

st.header("XGBoost ML Forecast Enhancement")

predicted_aqi = None

if model is not None:

    try:

        feature_values = np.array([[
            temperature,
            humidity,
            wind_speed,
            wind_direction,
            pbl_height,
            pm25,
            pm10,
            ozone,
            no2,
            so2,
            total_fires
        ]])

        predicted_aqi = float(
            model.predict(feature_values)[0]
        )

        predicted_aqi = max(
            0,
            predicted_aqi
        )

    except Exception as e:

        st.warning(
            f"XGBoost prediction could not be calculated: {e}"
        )

else:

    st.warning(
        "xgboost_aqi_model.pkl was not found."
    )


if predicted_aqi is not None:

    ml_risk = get_risk(predicted_aqi)

    change = predicted_aqi - current_aqi

    x1, x2, x3 = st.columns(3)

    x1.metric(
        "Current AQI",
        f"{current_aqi:.0f}"
    )

    x2.metric(
        "Predicted AQI – 24 Hours",
        f"{predicted_aqi:.0f}"
    )

    x3.metric(
        "ML Forecast Risk",
        ml_risk
    )

    if change > 0:

        st.warning(
            f"XGBoost predicts an AQI increase of approximately "
            f"**{abs(change):.0f} points** over the next 24 hours."
        )

    elif change < 0:

        st.info(
            f"XGBoost predicts an AQI decrease of approximately "
            f"**{abs(change):.0f} points** over the next 24 hours."
        )

    else:

        st.info(
            "XGBoost predicts approximately stable AQI conditions."
        )


# =========================================================
# 72 HOUR AQI FORECAST
# =========================================================

st.header("72-Hour AQI Forecast")

hourly_air = air["hourly"]

forecast = pd.DataFrame({
    "Time": pd.to_datetime(
        hourly_air["time"]
    ),
    "AQI": hourly_air["us_aqi"]
})

forecast = forecast.dropna().head(73)


fig = px.line(
    forecast,
    x="Time",
    y="AQI",
    markers=True,
    title=f"{location} – 72 Hour AQI Forecast"
)

fig.update_layout(
    xaxis_title="Forecast Time",
    yaxis_title="AQI",
    height=450
)

st.plotly_chart(
    fig,
    use_container_width=True
)


forecast_table = forecast.copy()

forecast_table["Time"] = (
    forecast_table["Time"]
    .dt.strftime("%d-%b %H:%M")
)

forecast_table["Risk"] = forecast_table[
    "AQI"
].apply(get_risk)

forecast_table["AQI"] = forecast_table[
    "AQI"
].round(0)

st.dataframe(
    forecast_table[
        ["Time", "AQI", "Risk"]
    ],
    use_container_width=True,
    hide_index=True
)


# =========================================================
# FUTURE RISK
# =========================================================

st.header("Risk & Warning")

maximum_forecast = float(
    forecast["AQI"].max()
)

future_risk = get_risk(maximum_forecast)


r1, r2, r3 = st.columns(3)

r1.metric(
    "Current AQI",
    f"{current_aqi:.0f}"
)

if predicted_aqi is not None:

    r2.metric(
        "ML 24-Hour AQI",
        f"{predicted_aqi:.0f}"
    )

else:

    r2.metric(
        "ML 24-Hour AQI",
        "N/A"
    )

r3.metric(
    "72-Hour Maximum Risk",
    future_risk
)


# =========================================================
# RECOMMENDED ACTIONS
# =========================================================

st.subheader("Recommended Preventive Actions")

actions = []


if current_aqi >= 300:

    actions.extend([
        "Emergency-level pollution control measures",
        "Restrict major construction and dust-generating activities",
        "Intensify high-emission vehicle enforcement",
        "Implement strict traffic congestion control",
        "Issue strong public health warning"
    ])

elif current_aqi >= 200:

    actions.extend([
        "Increase traffic congestion monitoring",
        "Strengthen construction dust suppression",
        "Conduct high-emission vehicle checking",
        "Promote public transport and EV usage",
        "Issue health advisory for sensitive groups"
    ])

elif current_aqi >= 150:

    actions.extend([
        "Monitor traffic congestion and major emission zones",
        "Increase road and construction-site dust suppression",
        "Monitor vehicle emission hotspots",
        "Encourage public transport usage",
        "Provide advisory for sensitive groups"
    ])

else:

    actions.extend([
        "Continue air-quality monitoring",
        "Monitor construction dust",
        "Monitor traffic-related emissions"
    ])


if wind_speed < 2:

    actions.append(
        "Low wind — closely monitor pollution accumulation"
    )

elif wind_speed > 6:

    actions.append(
        "Strong wind — monitor regional pollutant transport"
    )


if pbl_height < 500:

    actions.append(
        "Low PBL height — closely monitor near-ground pollution"
    )


if total_fires >= 100:

    actions.append(
        "High regional fire activity — increase source monitoring"
    )

elif total_fires >= 25:

    actions.append(
        "Regional fire activity detected — monitor pollutant transport"
    )

else:

    actions.append(
        "Limited regional fire activity — continue satellite monitoring"
    )


if not fire_df.empty:

    actions.append(
        f"Regional pollutants may be transported towards "
        f"the estimated **{direction_name}** direction"
    )


for action in actions:

    st.write(action)


# =========================================================
# DECISION DASHBOARD MAP
# =========================================================

st.header("Delhi NCR Decision Dashboard")

st.subheader("AQI Risk + Regional Fire Map")

map_rows = []


for name, coords in locations.items():

    try:

        w, a = get_live_data(name)

        aqi_value = a[
            "current"
        ]["us_aqi"]

        risk = get_risk(aqi_value)

        map_rows.append({
            "Location": name,
            "Latitude": coords[0],
            "Longitude": coords[1],
            "AQI": aqi_value,
            "Risk": risk,
            "Selected": name == location,
            "Radius": 11000 if name == location else 7000,
            "Color": risk_color(risk)
        })

    except Exception:

        pass


map_df = pd.DataFrame(map_rows)


layers = []


# =========================================================
# AQI LOCATION LAYER
# =========================================================

if not map_df.empty:

    location_layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position="[Longitude, Latitude]",
        get_radius="Radius",
        get_fill_color="Color",
        pickable=True
    )

    layers.append(location_layer)


# =========================================================
# FIRE LAYER
# =========================================================

if not fire_df.empty:

    fire_df["Fire Radius"] = (
        fire_df["frp"]
        .fillna(1)
        .clip(lower=1)
        * 150
    )

    fire_df["Fire Color"] = [
        [255, 70, 0, 230]
        for _ in range(len(fire_df))
    ]

    fire_layer = pdk.Layer(
        "ScatterplotLayer",
        data=fire_df,
        get_position="[longitude, latitude]",
        get_radius="Fire Radius",
        get_fill_color="Fire Color",
        pickable=True
    )

    layers.append(fire_layer)


# =========================================================
# PLUME DIRECTION LINE
# =========================================================

if not fire_df.empty:

    end_distance = transport_distance / 111

    angle = math.radians(transport_direction)

    end_lat = latitude + (
        end_distance * math.cos(angle)
    )

    end_lon = longitude + (
        end_distance * math.sin(angle)
        / max(math.cos(math.radians(latitude)), 0.1)
    )

    plume_df = pd.DataFrame({
        "start": [
            [longitude, latitude]
        ],
        "end": [
            [end_lon, end_lat]
        ]
    })

    plume_layer = pdk.Layer(
        "LineLayer",
        data=plume_df,
        get_source_position="start",
        get_target_position="end",
        get_width=6,
        pickable=True
    )

    layers.append(plume_layer)


# =========================================================
# MAP DISPLAY
# =========================================================

if layers:

    map_view = pdk.ViewState(
        latitude=29.3,
        longitude=76.5,
        zoom=6.8,
        pitch=0
    )

    st.pydeck_chart(
        pdk.Deck(
            layers=layers,
            initial_view_state=map_view,
            tooltip={
                "html":
                "<b>{Location}</b>"
                "<br/>AQI: {AQI}"
                "<br/>Risk: {Risk}"
                "<br/><br/>"
                "Fire Region: {Region}"
                "<br/>FRP: {frp}"
                "<br/>Date: {acq_date}"
                "<br/>Time: {acq_time}"
                "<br/>Confidence: {confidence}"
            }
        )
    )


# =========================================================
# MAP LEGEND
# =========================================================

st.markdown("""
### Map Legend

**Good** → AQI 0–50

**Moderate** → AQI 51–100

**High** → AQI 101–200

**Very High** → AQI 201–300

**Severe** → AQI 300+

**Fire hotspot** → NASA FIRMS satellite detection

**Line** → Estimated downwind transport direction
""")


# =========================================================
# LOCATION OVERVIEW
# =========================================================

st.subheader("Location-wise AQI Overview")

if not map_df.empty:

    overview = map_df[
        ["Location", "AQI", "Risk"]
    ].copy()

    overview["AQI"] = overview[
        "AQI"
    ].round(0)

    st.dataframe(
        overview,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# MODEL INFORMATION
# =========================================================

st.header("Model Information")

st.info(
    "The dashboard integrates live meteorological data, live air-quality "
    "data, NASA FIRMS satellite fire hotspots and a trained XGBoost model. "
    "XGBoost provides a 24-hour AQI prediction using weather, air-quality "
    "and fire-related features. The plume layer provides a prototype "
    "wind-based pollutant transport estimate. Full WRF-Chem coupled "
    "atmospheric dispersion modelling is considered a future modelling stage."
)


# =========================================================
# FOOTER
# =========================================================

st.caption(
    "AEROCAST | Air Pollution–Weather Coupled Forecasting System | Delhi NCR"
)