
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# 1. LOAD DATA

project_path = Path(__file__).resolve().parents[1]

df = pd.read_csv(project_path / "data" / "monthly_sales.csv")

df["Month"] = pd.to_datetime(df["Month"])
df = df.sort_values("Month").reset_index(drop=True)


# 2. FEATURE ENGINEERING

df["Month_Number"] = range(1, len(df) + 1)

df["Month_Sin"] = np.sin(
    2 * np.pi * df["Month"].dt.month / 12
)

df["Month_Cos"] = np.cos(
    2 * np.pi * df["Month"].dt.month / 12
)


# 3. PREPARE DATA

features = ["Month_Number", "Month_Sin", "Month_Cos"]

X = df[features]
y = df["Sales"]


# 4. TIME SERIES CROSS VALIDATION

tscv = TimeSeriesSplit(
    n_splits=3,
    test_size=4
)


# 5. MODELS

models = {
    "Linear Regression": lambda: LinearRegression(),

    "Random Forest": lambda: RandomForestRegressor(
        n_estimators=200,
        max_depth=4,
        min_samples_leaf=2,
        random_state=42
    )
}


# 6. MODEL EVALUATION

results = []

for model_name, model_factory in models.items():

    print(f"\n========== {model_name} ==========")

    for fold, (train_index, test_index) in enumerate(
        tscv.split(X), start=1
    ):

        X_train = X.iloc[train_index]
        X_test = X.iloc[test_index]

        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]

        model = model_factory()

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        results.append({
            "Model": model_name,
            "Fold": fold,
            "MAE": mae,
            "RMSE": rmse
        })

        print(f"\nFold {fold}")
        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")


# 7. SEASONAL NAIVE BASELINE

print("\n========== SEASONAL NAIVE ==========")

for fold, (train_index, test_index) in enumerate(
    tscv.split(X), start=1
):

    y_test = y.iloc[test_index]

    predictions = y.iloc[test_index - 12].to_numpy()

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    results.append({
        "Model": "Seasonal Naive",
        "Fold": fold,
        "MAE": mae,
        "RMSE": rmse
    })

    print(f"\nFold {fold}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")


# 8. FINAL COMPARISON

results_df = pd.DataFrame(results)

print("\n========== ALL RESULTS ==========")
print(results_df.to_string(index=False))

summary = results_df.groupby("Model")[["MAE", "RMSE"]].mean()

print("\n========== AVERAGE MODEL PERFORMANCE ==========")
print(summary.round(2))
