import pandas as pd

# ============================================
# 1. Load raw dataset
# ============================================

df = pd.read_csv("data/4238327.csv")


# ============================================
# 2. Remove station with insufficient data
# ============================================

# Raisen has only one observation,
# so it cannot be used for meaningful modeling.
df = df[df["NAME"] != "RAISEN, IN"].copy()


# ============================================
# 3. Convert DATE to datetime
# ============================================

df["DATE"] = pd.to_datetime(df["DATE"])


# ============================================
# 4. Temperature values
# ============================================

# TMAX and TMIN in this CSV are already
# represented in degrees Celsius.
#
# Therefore, DO NOT divide them by 10.


# ============================================
# 5. Sort data
# ============================================

# Sorting is important before creating
# tomorrow's heatwave target.
df = df.sort_values(["NAME", "DATE"])


# ============================================
# 6. Calculate 95th-percentile threshold
#    separately for each station
# ============================================

thresholds = (
    df.groupby("NAME")["TMAX"]
    .transform(lambda x: x.quantile(0.95))
)


# ============================================
# 7. Create today's heatwave label
# ============================================

# Heatwave = 1 when today's maximum
# temperature is at or above the station's
# historical 95th-percentile temperature.
#
# Otherwise Heatwave = 0.

df["Heatwave"] = (
    df["TMAX"] >= thresholds
).astype(int)


# ============================================
# 8. Create tomorrow's heatwave target
# ============================================

# Shift within each station so that:
#
# Today's TMAX + TMIN
#          ↓
# Tomorrow's Heatwave
#
# We use groupby() so one station's data
# never gets connected to another station.

df["Heatwave_Tomorrow"] = (
    df.groupby("NAME")["Heatwave"]
    .shift(-1)
)


# ============================================
# 9. Keep usable rows for classification
# ============================================

# The classification model will use:
#
# TMAX + TMIN → Heatwave_Tomorrow
#
# Therefore, we require TMAX, TMIN and
# tomorrow's target to be available.

df = df.dropna(
    subset=["TMAX", "TMIN", "Heatwave_Tomorrow"]
)


# ============================================
# 10. Temperature sanity check
# ============================================

print("\nTemperature check:")
print(df[["TMAX", "TMIN"]].describe())


# ============================================
# 11. Display heatwave threshold per station
# ============================================

print("\nHeatwave threshold by station:")

threshold_table = (
    df.groupby("NAME")["TMAX"]
    .quantile(0.95)
)

print(threshold_table)


# ============================================
# 12. Display final dataset information
# ============================================

print("\nPreprocessing complete!")

print("Processed shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nHeatwave distribution:")
print(df["Heatwave"].value_counts())

print("\nTomorrow's heatwave distribution:")
print(df["Heatwave_Tomorrow"].value_counts())


# ============================================
# 13. Save processed dataset
# ============================================

df.to_csv(
    "data/heatshield_processed.csv",
    index=False
)

print("\nSaved to:")
print("data/heatshield_processed.csv")