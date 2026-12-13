import streamlit as st
import pandas as pd
import requests
from io import StringIO
from datetime import datetime, timedelta

# -----------------------------
# Load training data
# -----------------------------
print("Loading training dataset...")

df = pd.read_csv("delhi_training_data.csv")
df["time"] = pd.to_datetime(df["time"])

# -----------------------------
# FIRMS settings
# -----------------------------
map_key = st.secrets["FIRMS_MAP_KEY"]

# Punjab + Haryana region
bbox = "73.8,27.6,77.6,32.6"

# Use standard-processing VIIRS data for historical dates
source = "VIIRS_SNPP_SP"

start_date = datetime(2025, 1, 1)
end_date = datetime(2025, 12, 31)

all_fire = []

current_date = start_date

print("Downloading historical FIRMS data...")
print("Punjab + Haryana | 2025")

# -----------------------------
# Download in 5-day batches
# -----------------------------
while current_date <= end_date:

    batch_end = min(
        current_date + timedelta(days=4),
        end_date
    )

    date_str = current_date.strftime("%Y-%m-%d")

    url = (
        "https://firms.modaps.eosdis.nasa.gov/"
        "api/area/csv/"
        f"{map_key}/{source}/"
        f"{bbox}/5/{date_str}"
    )

    print(
        f"Downloading: "
        f"{current_date.date()} → {batch_end.date()}"
    )

    try:

        response = requests.get(
            url,
            timeout=60
        )

        response.raise_for_status()

        fire = pd.read_csv(
            StringIO(response.text)
        )

        if len(fire) > 0:
            all_fire.append(fire)

        print(
            "  Fire records:",
            len(fire)
        )

    except Exception as e:

        print(
            "  ⚠️ Error:",
            e
        )

    current_date = batch_end + timedelta(days=1)


# -----------------------------
# Combine fire records
# -----------------------------
if all_fire:

    fire = pd.concat(
        all_fire,
        ignore_index=True
    )

    print(
        "\nTotal fire records:",
        len(fire)
    )

else:

    fire = pd.DataFrame()

    print(
        "\n⚠️ No fire records downloaded."
    )


# -----------------------------
# Create hourly fire count
# -----------------------------
if len(fire) > 0:

    fire["acq_datetime"] = pd.to_datetime(
        fire["acq_date"].astype(str)
        + " "
        + fire["acq_time"].astype(str).str.zfill(4),
        errors="coerce"
    )

    fire = fire.dropna(
        subset=["acq_datetime"]
    )

    fire["time"] = (
        fire["acq_datetime"]
        .dt.floor("h")
    )

    fire_hourly = (
        fire.groupby("time")
        .size()
        .reset_index(
            name="fire_count"
        )
    )

else:

    fire_hourly = pd.DataFrame(
        columns=[
            "time",
            "fire_count"
        ]
    )


# -----------------------------
# Merge with training data
# -----------------------------
df = pd.merge(
    df,
    fire_hourly,
    on="time",
    how="left"
)

df["fire_count"] = (
    df["fire_count"]
    .fillna(0)
)


# -----------------------------
# Save final dataset
# -----------------------------
df.to_csv(
    "final_training_data.csv",
    index=False
)

print("\n================================")
print("✅ FIRE DATA INTEGRATION COMPLETE")
print("================================")

print(
    "Rows:",
    len(df)
)

print(
    "Fire count maximum:",
    df["fire_count"].max()
)

print(
    "Hours with fire activity:",
    (df["fire_count"] > 0).sum()
)

print(
    "Saved as: final_training_data.csv"
)