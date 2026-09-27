import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/4238327.csv")

# Convert date
df["DATE"] = pd.to_datetime(df["DATE"])

# Stations with enough data for analysis
valid_stations = [
    "BHOPAL BAIRAGARH, IN",
    "BOMBAY SANTACRUZ, IN",
    "JAIPUR SANGANER, IN",
    "LUCKNOW AMAUSI, IN",
    "NEW DELHI PALAM, IN",
    "NEW DELHI SAFDARJUN, IN"
]

for station in valid_stations:

    station_data = df[
        (df["NAME"] == station) &
        (df["TMAX"].notna())
    ].copy()

    plt.figure(figsize=(12, 5))

    plt.plot(
        station_data["DATE"],
        station_data["TMAX"]
    )

    plt.title(f"TMAX over Time - {station}")
    plt.xlabel("Date")
    plt.ylabel("Maximum Temperature (°C)")

    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.show()