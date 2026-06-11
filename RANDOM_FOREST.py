import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


INPUT_FILE = "mrf_enterprise_data_dynamic.csv"
OUTPUT_FILE = "mrf_2026_rf_forecast.csv"
FORECAST_YEAR = 2026

df = pd.read_csv(INPUT_FILE)
df["Date"] = pd.to_datetime(df["Date"])
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["DayOfWeek"] = df["Date"].dt.dayofweek

train_df = df[df["Year"] < FORECAST_YEAR].copy()
future_df = df[df["Year"] == FORECAST_YEAR].copy()

combined = pd.concat([train_df, future_df], ignore_index=True)
combined_encoded = pd.get_dummies(combined, columns=["Zone", "Tyre_Type"])

features = [
    "Year",
    "Month",
    "DayOfWeek",
    "Price",
    "Is_Promotion",
    "Zone_East_Hub",
    "Zone_North_Hub",
    "Zone_South_Hub",
    "Zone_West_Hub",
    "Tyre_Type_Agricultural",
    "Tyre_Type_Commercial_Truck",
    "Tyre_Type_Passenger_Car",
]

train_encoded = combined_encoded.iloc[: len(train_df)].copy()
future_encoded = combined_encoded.iloc[len(train_df) :].copy()

X_train = train_encoded[features]
y_train = train_encoded["Sales"]
X_future = future_encoded[features]

model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

future_df["Predicted_Sales"] = model.predict(X_future)
future_df["Predicted_Sales"] = np.round(future_df["Predicted_Sales"]).astype(int)
future_df["Predicted_Sales"] = future_df["Predicted_Sales"].clip(lower=0)

final_df = future_df[["Date", "Zone", "Tyre_Type", "Price", "Is_Promotion", "Predicted_Sales"]]
final_df.to_csv(OUTPUT_FILE, index=False)

print(f"Random Forest forecast saved to {OUTPUT_FILE}")
