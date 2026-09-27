import pandas as pd

df = pd.read_csv("data/4238327.csv")

# Remove station with only one observation
df = df[df["NAME"] != "RAISEN, IN"]

# Convert DATE to datetime
df["DATE"] = pd.to_datetime(df["DATE"])

# Sort by station and date
df = df.sort_values(["NAME", "DATE"])

print("Missing values by station:")
print(
    df.groupby("NAME")[["TMAX", "TMIN"]]
    .apply(lambda x: x.isnull().sum())
)

print("\nExample rows where TMAX is missing:")
print(
    df[df["TMAX"].isnull()]
    [["NAME", "DATE", "TMAX", "TMIN"]]
    .head(20)
)

print("\nExample rows where TMIN is missing:")
print(
    df[df["TMIN"].isnull()]
    [["NAME", "DATE", "TMAX", "TMIN"]]
    .head(20)
)
print("\nTemperature availability:")

both_available = df["TMAX"].notna() & df["TMIN"].notna()
only_tmax = df["TMAX"].notna() & df["TMIN"].isna()
only_tmin = df["TMAX"].isna() & df["TMIN"].notna()
both_missing = df["TMAX"].isna() & df["TMIN"].isna()

print("Both TMAX and TMIN available:", both_available.sum())
print("Only TMAX available:", only_tmax.sum())
print("Only TMIN available:", only_tmin.sum())
print("Both missing:", both_missing.sum())