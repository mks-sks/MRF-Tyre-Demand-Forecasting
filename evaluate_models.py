from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parent
KEYS = ["Date", "Zone", "Tyre_Type"]
ACTUAL_FILE = "mrf_enterprise_data_dynamic.csv"
FORECAST_FILES = {
    "Prophet": ("mrf_2026_prophet_forecast.csv", "Predicted_Sales"),
    "Random Forest": ("mrf_2026_rf_forecast.csv", "Predicted_Sales"),
    "XGBoost": ("mrf_2026_xgb_forecast.csv", "Predicted_Sales"),
}
OUTPUT_FILE = "model_metrics.csv"

actual = pd.read_csv(ROOT / ACTUAL_FILE, parse_dates=["Date"])
actual = actual[actual["Date"].dt.year == 2026][["Date", "Zone", "Tyre_Type", "Sales"]]

if len(actual) != 4380 or actual[KEYS].isna().any().any() or actual.duplicated(KEYS).any():
    raise ValueError("Expected 4,380 unique daily zone and tyre records for 2026")
if not np.isfinite(actual["Sales"]).all() or not actual["Sales"].ne(0).any():
    raise ValueError("Actual sales must be finite with at least one nonzero value for MAPE")

results = []

for model_name, (forecast_file, prediction_column) in FORECAST_FILES.items():
    forecast = pd.read_csv(ROOT / forecast_file, parse_dates=["Date"])
    comparison = actual.merge(
        forecast[["Date", "Zone", "Tyre_Type", prediction_column]],
        on=KEYS,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    missing = (comparison["_merge"] == "left_only").sum()
    extra = (comparison["_merge"] == "right_only").sum()
    if missing or extra:
        raise ValueError(f"{model_name} has {missing} missing and {extra} unexpected forecasts")
    if not np.isfinite(comparison[prediction_column]).all():
        raise ValueError(f"{model_name} predictions must all be finite")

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
metrics.to_csv(ROOT / OUTPUT_FILE, index=False)

print(metrics.to_string(index=False))
print(f"\nMetrics saved to {OUTPUT_FILE}")
