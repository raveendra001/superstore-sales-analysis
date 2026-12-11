
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# 1. LOAD DATA

project_path = Path(__file__).resolve().parents[1]

data_path = project_path / "data" / "monthly_sales.csv"

df = pd.read_csv(data_path)

df["Month"] = pd.to_datetime(df["Month"])
df = df.sort_values("Month").reset_index(drop=True)

df["Month_Number"] = range(1, len(df) + 1)


# 2. PREPARE FEATURES

X = df[["Month_Number"]]
y = df["Sales"]


# 3. CREATE TIME SERIES CROSS VALIDATION

tscv = TimeSeriesSplit(
    n_splits=3,
    test_size=4
)


# 4. DEFINE MODELS

models = {
    "Linear Regression": lambda: LinearRegression(),

    "Random Forest": lambda: RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )
}


# 5. EVALUATE MODELS

all_results = []

for model_name, model_factory in models.items():

    print(f"\n========== {model_name} ==========")

    fold = 1

    for train_index, test_index in tscv.split(X):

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

        all_results.append({
            "Model": model_name,
            "Fold": fold,
            "MAE": mae,
            "RMSE": rmse
        })

        print(f"\nFold {fold}")
        print(f"Training samples: {len(train_index)}")
        print(f"Testing samples: {len(test_index)}")
        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")

        fold += 1


# 6. DISPLAY FINAL RESULTS

results_df = pd.DataFrame(all_results)

print("\n========== CROSS VALIDATION RESULTS ==========")
print(results_df.to_string(index=False))

summary = results_df.groupby("Model")[["MAE", "RMSE"]].mean()

print("\n========== AVERAGE PERFORMANCE ==========")
print(summary.round(2))
