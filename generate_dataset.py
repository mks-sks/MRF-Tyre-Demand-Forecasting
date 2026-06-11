import numpy as np
import pandas as pd


np.random.seed(42)

START_DATE = "2016-01-01"
END_DATE = "2026-12-31"
OUTPUT_FILE = "mrf_enterprise_data_dynamic.csv"

dates = pd.date_range(start=START_DATE, end=END_DATE, freq="D")
zones = ["North_Hub", "South_Hub", "East_Hub", "West_Hub"]

products = {
    "Passenger_Car": {"base": 150, "price": 6000, "spike_months": [10, 11, 12], "boost": 1.8},
    "Commercial_Truck": {"base": 80, "price": 25000, "spike_months": [6, 7], "boost": 1.3},
    "Agricultural": {"base": 30, "price": 18000, "spike_months": [3, 4, 9, 10], "boost": 2.5},
}

zone_effects = {
    "North_Hub": {"Passenger_Car": 1.4, "Commercial_Truck": 0.9, "Agricultural": 0.7},
    "South_Hub": {"Passenger_Car": 0.8, "Commercial_Truck": 1.5, "Agricultural": 0.6},
    "East_Hub": {"Passenger_Car": 0.7, "Commercial_Truck": 0.8, "Agricultural": 1.8},
    "West_Hub": {"Passenger_Car": 1.1, "Commercial_Truck": 1.2, "Agricultural": 0.9},
}

rolling_base = {product: specs["base"] for product, specs in products.items()}
base_daily_growth = 0.05 / 365.25
cycle_length_years = 4.0
rows = []

for date in dates:
    years_passed = (date - pd.to_datetime(START_DATE)).days / 365.25
    economic_cycle = np.sin(years_passed * (2 * np.pi / cycle_length_years)) * (0.03 / 365.25)
    daily_volatility = np.random.normal(0, 0.005 / 365.25)
    current_growth_rate = base_daily_growth + economic_cycle + daily_volatility

    for product in products:
        rolling_base[product] *= 1 + current_growth_rate

    is_promotion = 1 if np.random.random() < 0.10 else 0
    promotion_boost = 1.25 if is_promotion else 1.0

    for zone in zones:
        for product, specs in products.items():
            season_effect = specs["boost"] if date.month in specs["spike_months"] else 1.0
            if product == "Agricultural" and date.month not in specs["spike_months"]:
                season_effect = 0.2

            current_price = specs["price"] * np.random.uniform(0.98, 1.02)
            price_impact = 1.0 - ((current_price - specs["price"]) / specs["price"])
            observation_noise = np.random.normal(0, 2)

            sales = int(
                rolling_base[product]
                * zone_effects[zone][product]
                * season_effect
                * price_impact
                * promotion_boost
                + observation_noise
            )

            rows.append([date, zone, product, round(current_price, 2), is_promotion, max(0, sales)])

df = pd.DataFrame(rows, columns=["Date", "Zone", "Tyre_Type", "Price", "Is_Promotion", "Sales"])
df.to_csv(OUTPUT_FILE, index=False)

print(f"Dataset saved to {OUTPUT_FILE}")
