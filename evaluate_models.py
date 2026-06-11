import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


ACTUAL_FILE = "mrf_enterprise_data_dynamic.csv"
FORECAST_FILES = {
    "Prophet": ("mrf_2026_prophet_forecast.csv", "Predicted_Sales"),
    "Random Forest": ("mrf_2026_rf_forecast.csv", "Predicted_Sales"),
    "XGBoost": ("mrf_2026_xgb_forecast.csv", "Predicted_Sales"),
}
OUTPUT_FILE = "model_metrics.csv"

actual = pd.read_csv(ACTUAL_FILE, parse_dates=["Date"])
actual = actual[actual["Date"].dt.year == 2026][["Date", "Zone", "Tyre_Type", "Sales"]]

results = []

for model_name, (forecast_file, prediction_column) in FORECAST_FILES.items():
    forecast = pd.read_csv(forecast_file, parse_dates=["Date"])
    comparison = actual.merge(
        forecast[["Date", "Zone", "Tyre_Type", prediction_column]],
        on=["Date", "Zone", "Tyre_Type"],
        how="inner",
    )

    y_true = comparison["Sales"]
    y_pred = comparison[prediction_column]
    nonzero = y_true != 0

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100

    results.append(
        {
            "Model": model_name,
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "MAPE_Percent": round(mape, 2),
            "Records": len(comparison),
        }
    )

metrics = pd.DataFrame(results).sort_values("MAE")
metrics.to_csv(OUTPUT_FILE, index=False)

print(metrics.to_string(index=False))
print(f"\nMetrics saved to {OUTPUT_FILE}")
