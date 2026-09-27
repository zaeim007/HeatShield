import pandas as pd


# ============================================
# 1. Load processed dataset
# ============================================

df = pd.read_csv("data/heatshield_processed.csv")

df["DATE"] = pd.to_datetime(df["DATE"])

# Extract year
df["YEAR"] = df["DATE"].dt.year


# ============================================
# 2. Observations by station and year
# ============================================

observations = (
    df.groupby(["NAME", "YEAR"])
      .size()
      .unstack(fill_value=0)
)

print("=" * 75)
print("OBSERVATIONS BY STATION AND YEAR")
print("=" * 75)

print(observations)


# ============================================
# 3. Heatwaves by station and year
# ============================================

heatwaves = (
    df.groupby(["NAME", "YEAR"])["Heatwave"]
      .sum()
      .unstack(fill_value=0)
)

print("\n")
print("=" * 75)
print("HEATWAVES BY STATION AND YEAR")
print("=" * 75)

print(heatwaves)


# ============================================
# 4. Total observations by station
# ============================================

station_total = (
    df.groupby("NAME")
      .size()
      .sort_values(ascending=False)
)

print("\n")
print("=" * 75)
print("TOTAL OBSERVATIONS BY STATION")
print("=" * 75)

print(station_total)


# ============================================
# 5. Total heatwaves by station
# ============================================

station_heatwaves = (
    df.groupby("NAME")["Heatwave"]
      .sum()
      .sort_values(ascending=False)
)

print("\n")
print("=" * 75)
print("TOTAL HEATWAVES BY STATION")
print("=" * 75)

print(station_heatwaves)


# ============================================
# 6. Heatwave percentage by station
# ============================================

station_summary = pd.DataFrame({
    "Observations": station_total,
    "Heatwaves": station_heatwaves
})

station_summary["Heatwave %"] = (
    station_summary["Heatwaves"]
    / station_summary["Observations"]
    * 100
)

print("\n")
print("=" * 75)
print("STATION HEATWAVE SUMMARY")
print("=" * 75)

print(
    station_summary.to_string(
        float_format=lambda x: f"{x:.2f}"
    )
)


# ============================================
# 7. Heatwaves in training vs testing period
# ============================================

train = df[df["YEAR"] <= 2022]
test = df[df["YEAR"] >= 2023]

train_heatwaves = (
    train.groupby("NAME")["Heatwave"]
         .sum()
         .sort_values(ascending=False)
)

test_heatwaves = (
    test.groupby("NAME")["Heatwave"]
        .sum()
        .sort_values(ascending=False)
)

comparison = pd.DataFrame({
    "2015-2022 Heatwaves": train_heatwaves,
    "2023-2024 Heatwaves": test_heatwaves
}).fillna(0)

print("\n")
print("=" * 75)
print("TRAINING VS TESTING HEATWAVES")
print("=" * 75)

print(comparison)