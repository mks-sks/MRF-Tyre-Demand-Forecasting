import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder


INPUT_FILE = "mrf_enterprise_data_dynamic.csv"
OUTPUT_FILE = "mrf_2026_xgb_forecast.csv"
FORECAST_YEAR = 2026

df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["DayOfYear"] = df["Date"].dt.dayofyear
df["Quarter"] = df["Date"].dt.quarter

zone_encoder = LabelEncoder()
tyre_encoder = LabelEncoder()
df["Zone_Encoded"] = zone_encoder.fit_transform(df["Zone"])
df["Tyre_Type_Encoded"] = tyre_encoder.fit_transform(df["Tyre_Type"])

features = [
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "DayOfYear",
    "Quarter",
    "Price",
    "Is_Promotion",
    "Zone_Encoded",
    "Tyre_Type_Encoded",
]

train_df = df[df["Year"] < FORECAST_YEAR].copy()
future_df = df[df["Year"] == FORECAST_YEAR].copy()

X_train = train_df[features]
y_train = train_df["Sales"]
X_future = future_df[features]

model = xgb.XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
)
model.fit(X_train, y_train)

future_df["Predicted_Sales"] = model.predict(X_future)
future_df["Predicted_Sales"] = future_df["Predicted_Sales"].clip(lower=0).round(0).astype(int)

final_df = future_df[["Date", "Zone", "Tyre_Type", "Price", "Is_Promotion", "Predicted_Sales"]]
final_df.to_csv(OUTPUT_FILE, index=False)

print(f"XGBoost forecast saved to {OUTPUT_FILE}")
