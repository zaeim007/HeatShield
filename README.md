# HeatShield AI

## Heatwave Data Analysis and Next-Day Prediction

HeatShield AI is a data analysis and basic machine learning project that analyzes historical temperature and heatwave patterns across multiple weather stations in India and predicts whether a heatwave is likely to occur on the following day.

The project focuses on understanding historical weather patterns through data analysis and applying a simple machine learning model for next-day heatwave prediction.

---

## Objectives

* Analyze historical temperature data from multiple weather stations.
* Study heatwave occurrences across different stations and years.
* Identify temperature patterns and trends.
* Handle missing temperature observations during preprocessing.
* Build a basic machine learning model for next-day heatwave prediction.
* Present the analysis and prediction results through a simple dashboard.

---

## Dataset

The dataset contains historical weather observations from multiple Indian weather stations covering approximately **2015–2024**.

The project uses information such as:

* Date
* Weather station
* Maximum temperature (TMAX)
* Minimum temperature (TMIN)
* Latitude
* Longitude
* Elevation
* Heatwave indicator

The target variable used for prediction is:

```text
Heatwave_Tomorrow
```

which represents whether a heatwave is expected on the following day.

---

## Data Analysis

The project performs several exploratory analyses, including:

* Weather station distribution
* Heatwave frequency by station
* Heatwave frequency by year
* Average maximum temperature by year
* Missing TMAX analysis
* Consecutive missing-temperature periods
* Station-wise and year-wise observations

These analyses help identify differences in temperature and heatwave patterns between locations.

---

## Machine Learning

A time-based train/test split is used to avoid using future observations for training.

### Training period

```text
2015–2022
```

### Testing period

```text
2023–2024
```

The final model uses the following features:

```text
TMAX
TMIN
LATITUDE
LONGITUDE
ELEVATION
```

### Model

The final model is:

**Logistic Regression**

Several basic classification algorithms were initially evaluated, and Logistic Regression was selected for the final implementation because it provides a simple and interpretable approach suitable for the project's scope.

### Evaluation

The model is evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Confusion Matrix

Final time-based test performance:

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 98.51% |
| Precision | 79.25% |
| Recall    | 80.77% |
| F1-score  | 80.00% |
| ROC-AUC   | 99.54% |

The test set contained 1,412 observations, including 52 heatwave cases.

---

## Prediction

The trained model estimates the probability of a heatwave occurring the following day based on:

```text
TMAX
TMIN
Latitude
Longitude
Elevation
```

The saved model is located at:

```text
models/heatwave_model.pkl
```

The feature list is stored at:

```text
models/features.pkl
```

---

## Dashboard

The project includes a Flask-based dashboard that provides:

* Total observations
* Number of weather stations
* Total heatwaves
* Heatwaves by station
* Heatwaves by year
* Average TMAX by year
* Next-day heatwave prediction

Users can enter current weather and station information to obtain a predicted heatwave probability.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Flask
* Joblib
* HTML
* CSS
* Chart.js

---

## Project Scope

HeatShield is intentionally designed as a **data analysis and basic machine learning project**.

The primary focus is:

```text
Historical Data
      ↓
Data Cleaning
      ↓
Exploratory Analysis
      ↓
Heatwave Pattern Analysis
      ↓
Basic ML Prediction
      ↓
Dashboard Visualization
```

The project does not attempt to provide a production-grade weather forecasting system. Its purpose is to demonstrate practical data analysis, visualization, and basic machine learning for next-day heatwave prediction.

---

## Author

**Alzaim Ahmed**

B.Tech Computer Science and Engineering
