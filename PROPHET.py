import warnings

import numpy as np
import pandas as pd
from prophet import Prophet


warnings.filterwarnings("ignore")

INPUT_FILE = "mrf_enterprise_data_dynamic.csv"
OUTPUT_FILE = "mrf_2026_prophet_forecast.csv"
FORECAST_START = "2026-01-01"

df = pd.read_csv(INPUT_FILE)
df["Date"] = pd.to_datetime(df["Date"])
df["Combo"] = df["Zone"] + "___" + df["Tyre_Type"]

train_df = df[df["Date"] < FORECAST_START].copy()
future_actuals = df[df["Date"] >= FORECAST_START].copy()

forecasts = []

for combo in sorted(df["Combo"].unique()):
    combo_train = train_df[train_df["Combo"] == combo].copy()
    combo_future = future_actuals[future_actuals["Combo"] == combo].copy()

    prophet_train = combo_train[["Date", "Sales", "Is_Promotion"]].rename(
        columns={"Date": "ds", "Sales": "y"}
    )

    model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    model.add_regressor("Is_Promotion")
    model.fit(prophet_train)

    future = model.make_future_dataframe(periods=365, freq="D")
    future["Is_Promotion"] = (
        prophet_train["Is_Promotion"].tolist() + combo_future["Is_Promotion"].tolist()
    )

    forecast = model.predict(future)
    forecast_2026 = forecast[forecast["ds"] >= FORECAST_START][["ds", "yhat"]].copy()
    forecast_2026 = forecast_2026.rename(columns={"ds": "Date", "yhat": "Predicted_Sales"})
    forecast_2026["Combo"] = combo
    forecast_2026["Is_Promotion"] = combo_future["Is_Promotion"].tolist()

    forecasts.append(forecast_2026)

final_df = pd.concat(forecasts, ignore_index=True)
final_df[["Zone", "Tyre_Type"]] = final_df["Combo"].str.split("___", expand=True)
final_df["Predicted_Sales"] = np.maximum(0, np.round(final_df["Predicted_Sales"]).astype(int))
final_df = final_df[["Date", "Zone", "Tyre_Type", "Is_Promotion", "Predicted_Sales"]]
final_df.to_csv(OUTPUT_FILE, index=False)

print(f"Prophet forecast saved to {OUTPUT_FILE}")
