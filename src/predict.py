import joblib
import pandas as pd


# ============================================
# 1. Load trained model
# ============================================

model = joblib.load("models/heatwave_model.pkl")


# ============================================
# 2. Load features
# ============================================

features = joblib.load("models/features.pkl")


# ============================================
# 3. Prediction function
# ============================================

def predict_heatwave(tmax, tmin, latitude, longitude, elevation):

    data = pd.DataFrame([{
        "TMAX": tmax,
        "TMIN": tmin,
        "LATITUDE": latitude,
        "LONGITUDE": longitude,
        "ELEVATION": elevation
    }])

    # Make prediction
    prediction = model.predict(data)[0]

    # Get probability
    probability = model.predict_proba(data)[0][1]

    return prediction, probability


# ============================================
# 4. Test prediction
# ============================================

if __name__ == "__main__":

    # Example: New Delhi
    tmax = 43.0
    tmin = 28.0
    latitude = 28.55
    longitude = 77.10
    elevation = 216.0

    prediction, probability = predict_heatwave(
        tmax,
        tmin,
        latitude,
        longitude,
        elevation
    )

    print("\n" + "=" * 50)
    print("HEATSHIELD AI - HEATWAVE PREDICTION")
    print("=" * 50)

    print(f"\nTMAX: {tmax} °C")
    print(f"TMIN: {tmin} °C")
    print(f"Latitude: {latitude}")
    print(f"Longitude: {longitude}")
    print(f"Elevation: {elevation} m")

    print("\nHeatwave probability:")
    print(f"{probability * 100:.2f}%")

    if prediction == 1:
        print("\nPrediction: HEATWAVE TOMORROW")
    else:
        print("\nPrediction: NO HEATWAVE TOMORROW")