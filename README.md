# Tyre Demand Forecasting and Model Comparison

This project compares Prophet, Random Forest, and XGBoost for daily tyre-demand forecasting across four sales zones and three tyre categories.

## Dataset

The dataset is synthetic and covers January 2016 through December 2026. It contains daily values for:

* Sales zone
* Tyre type
* Price
* Promotion status
* Sales quantity

The generation process includes product seasonality, zone effects, price variation, promotions, long-term growth, business cycles, and observation noise.

Data from 2016-2025 is used for model training. The generated 2026 records are held out as the comparison set and are not used as target values during training.

## Models

* Prophet with yearly and weekly seasonality and promotion as a regressor
* Random Forest with temporal, price, promotion, zone, and tyre-type features
* XGBoost with temporal, price, promotion, and encoded category features

## Evaluation

The models are evaluated on all 4,380 held-out 2026 records using MAE, RMSE, and MAPE.

| Model         |   MAE |  RMSE |   MAPE |
| ------------- | ----: | ----: | -----: |
| Prophet       | 16.51 | 24.35 | 34.02% |
| Random Forest |  8.77 | 10.82 |  9.10% |
| XGBoost       |  8.88 | 11.04 |  8.90% |

Random Forest has the lowest MAE and RMSE, while XGBoost has the lowest MAPE.

## Project Structure

```text
├── generate_dataset.py
├── PROPHET.py
├── RANDOM_FOREST.py
├── XGBoost.py
├── evaluate_models.py
│
├── App.html
│
├── mrf_enterprise_data_dynamic.csv
├── mrf_2026_prophet_forecast.csv
├── mrf_2026_rf_forecast.csv
├── mrf_2026_xgb_forecast.csv
├── model_metrics.csv
│
├── requirements.txt
├── README.md
├── .gitignore
│
└── screenshots/
    ├── dashboard.png
    ├── evaluation.png
    └── model_comparison.png
```

## Dashboard Preview

### Main Dashboard

![Dashboard](screenshots/dashboard.png)

### Model Evaluation

![Evaluation](screenshots/evaluation.png)

### Forecast Comparison

![Forecast](screenshots/model_comparison.png)

## Run Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python generate_dataset.py
python PROPHET.py
python RANDOM_FOREST.py
python XGBoost.py
python evaluate_models.py
```

Open `App.html` in a browser to view the interactive dashboard.
