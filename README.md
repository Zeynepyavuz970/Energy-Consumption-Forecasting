# Energy Consumption Forecasting

Forecasting household electricity consumption from minute-level smart meter data, using time-series feature engineering and a Random Forest regressor.

The notebook opens with notes on financial data quality and AI/ML applications in finance (forecasting, risk, model choice), then applies the same forecasting workflow to energy data.

## Data

[Household Power Consumption](https://www.kaggle.com/datasets/imtkaggleteam/household-power-consumption) (Kaggle, downloaded with `kagglehub`): about **1 million minute-level readings** from a single household starting December 2006. The target is `Global_active_power` (kW).

## Method

1. **Cleaning:** combine `Date` + `Time` into a sorted datetime index, convert to numeric with `errors="coerce"` (4,069 invalid values become NaN), fill gaps with linear interpolation and clip negative values to 0
2. **Feature engineering**
   - Calendar features: `hour`, `day`, `month`, `weekday`
   - Lag features: consumption 1 hour ago and 24 hours ago
   - Rolling means: 24-hour and 7-day moving averages
3. **Chronological train/test split** (80% / 20%, no shuffling, to avoid leaking the future into training)
4. `StandardScaler` + `RandomForestRegressor` (`n_estimators=50`, `max_depth=6`)
5. Evaluation with RMSE and a plot of actual vs. predicted consumption

## Results

| Split | Rows |
|---|---|
| Train | 830,796 |
| Test | 207,700 |

**Test RMSE: 0.79 kW**

## Run it

Open `Energy_Consumption_Forecasting.ipynb` in Google Colab (recommended) or Jupyter. Downloading the dataset with `kagglehub` may require Kaggle credentials.

```bash
pip install numpy pandas matplotlib scikit-learn kagglehub
```

## Tech stack

Python · pandas · NumPy · Matplotlib · scikit-learn · kagglehub
