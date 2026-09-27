from flask import Flask, render_template, request
import joblib
import os
import numpy as np
import pandas as pd

app = Flask(__name__)

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "heatwave_model.pkl"
)

FEATURES_PATH = os.path.join(
    BASE_DIR,
    "models",
    "features.pkl"
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "heatshield_processed.csv"
)


# ============================================================
# LOAD MODEL AND DATA
# ============================================================

model = joblib.load(MODEL_PATH)
features = joblib.load(FEATURES_PATH)

df = pd.read_csv(DATA_PATH)

df["DATE"] = pd.to_datetime(df["DATE"])


# ============================================================
# BASIC DATA ANALYSIS
# ============================================================

total_observations = len(df)

total_stations = df["NAME"].nunique()

total_heatwaves = int(
    df["Heatwave"].sum()
)


# ============================================================
# 1. HEATWAVES BY STATION
# ============================================================

station_data = (
    df.groupby("NAME")["Heatwave"]
    .sum()
    .sort_values(ascending=False)
)

station_labels = station_data.index.tolist()

station_values = (
    station_data
    .astype(int)
    .tolist()
)


# ============================================================
# 2. HEATWAVES BY YEAR
# ============================================================

year_data = (
    df.groupby(
        df["DATE"].dt.year
    )["Heatwave"]
    .sum()
)

year_labels = (
    year_data.index
    .astype(str)
    .tolist()
)

year_values = (
    year_data
    .astype(int)
    .tolist()
)


# ============================================================
# 3. AVERAGE TMAX BY YEAR
# ============================================================

temperature_data = (
    df.groupby(
        df["DATE"].dt.year
    )["TMAX"]
    .mean()
)

temperature_labels = (
    temperature_data.index
    .astype(str)
    .tolist()
)

temperature_values = [
    round(float(value), 2)
    if pd.notna(value)
    else None
    for value in temperature_data
]


# ============================================================
# 4. HEATWAVE PERCENTAGE BY STATION
# ============================================================

station_summary = (
    df.groupby("NAME")
    .agg(
        observations=("Heatwave", "count"),
        heatwaves=("Heatwave", "sum")
    )
)

station_summary["heatwave_percentage"] = (
    station_summary["heatwaves"]
    / station_summary["observations"]
    * 100
)

# Sort from highest to lowest percentage
station_summary = station_summary.sort_values(
    "heatwave_percentage",
    ascending=False
)

heatwave_percent_labels = (
    station_summary.index.tolist()
)

heatwave_percent_values = [
    round(float(value), 2)
    for value in station_summary[
        "heatwave_percentage"
    ]
]


# ============================================================
# MAIN ROUTE
# ============================================================

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    probability = None

    if request.method == "POST":

        # ----------------------------------------------------
        # Get user input
        # ----------------------------------------------------

        tmax = float(
            request.form["tmax"]
        )

        tmin = float(
            request.form["tmin"]
        )

        latitude = float(
            request.form["latitude"]
        )

        longitude = float(
            request.form["longitude"]
        )

        elevation = float(
            request.form["elevation"]
        )


        # ----------------------------------------------------
        # Create input for model
        # ----------------------------------------------------

        input_data = np.array([[
            tmax,
            tmin,
            latitude,
            longitude,
            elevation
        ]])


        # ----------------------------------------------------
        # Prediction probability
        # ----------------------------------------------------

        probability = (
            model.predict_proba(
                input_data
            )[0][1] * 100
        )


        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        prediction = model.predict(
            input_data
        )[0]


    # --------------------------------------------------------
    # Send everything to HTML
    # --------------------------------------------------------

    return render_template(
        "index.html",

        prediction=prediction,
        probability=probability,

        total_observations=total_observations,
        total_stations=total_stations,
        total_heatwaves=total_heatwaves,

        station_labels=station_labels,
        station_values=station_values,

        year_labels=year_labels,
        year_values=year_values,

        temperature_labels=temperature_labels,
        temperature_values=temperature_values,

        heatwave_percent_labels=heatwave_percent_labels,
        heatwave_percent_values=heatwave_percent_values
    )


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":
    app.run(debug=True)