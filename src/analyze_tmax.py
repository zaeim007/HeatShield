import pandas as pd

# Load raw dataset
df = pd.read_csv("data/4238327.csv")

# Convert date
df["DATE"] = pd.to_datetime(df["DATE"])

print("=" * 70)
print("TMAX AVAILABILITY BY STATION")
print("=" * 70)

tmax_by_station = df.groupby("NAME")["TMAX"].agg(
    total="count",
    missing=lambda x: x.isna().sum()
)

print(tmax_by_station)


print("\n" + "=" * 70)
print("TMAX AVAILABILITY BY YEAR")
print("=" * 70)

df["YEAR"] = df["DATE"].dt.year

tmax_by_year = (
    df.groupby(["NAME", "YEAR"])["TMAX"]
    .count()
    .unstack(fill_value=0)
)

print(tmax_by_year)


print("\n" + "=" * 70)
print("TMAX DATE RANGE")
print("=" * 70)

tmax_dates = (
    df[df["TMAX"].notna()]
    .groupby("NAME")["DATE"]
    .agg(["min", "max"])
)

print(tmax_dates)


print("\n" + "=" * 70)
print("TMAX MISSING PERCENTAGE")
print("=" * 70)

missing_percentage = (
    df.groupby("NAME")["TMAX"]
    .apply(lambda x: x.isna().mean() * 100)
    .round(2)
)

print(missing_percentage)


print("\n" + "=" * 70)
print("TOTAL TMAX VALUES")
print("=" * 70)

print("Total rows:", len(df))
print("Available TMAX:", df["TMAX"].notna().sum())
print("Missing TMAX:", df["TMAX"].isna().sum())