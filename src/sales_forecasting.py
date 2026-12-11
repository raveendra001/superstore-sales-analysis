from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np


# ==================================================
# 1. LOAD DATA
# ==================================================

data_path = Path(
    r"C:\Users\ravee\OneDrive\Dokumen\sales-analytics-forecasting\data\monthly_sales.csv"
)

df = pd.read_csv(data_path)

# Convert Month to datetime
df["Month"] = pd.to_datetime(df["Month"])

# Sort by date
df = df.sort_values("Month").reset_index(drop=True)


# ==================================================
# 2. CREATE TIME FEATURE
# ==================================================

# Create month number: 1, 2, 3, ..., 48
df["Month_Number"] = range(1, len(df) + 1)


# ==================================================
# 3. TRAIN / TEST SPLIT
# ==================================================

train = df.iloc[:36]
test = df.iloc[36:]

print("\n========== TRAIN / TEST ==========")
print(f"Training months: {len(train)}")
print(f"Testing months: {len(test)}")


# ==================================================
# 4. PREPARE DATA FOR MODEL
# ==================================================

X_train = train[["Month_Number"]]
y_train = train["Sales"]

X_test = test[["Month_Number"]]
y_test = test["Sales"]


# ==================================================
# 5. CREATE LINEAR REGRESSION MODEL
# ==================================================

model = LinearRegression()

# Train the model
model.fit(X_train, y_train)


# ==================================================
# 6. MAKE PREDICTIONS
# ==================================================

y_pred = model.predict(X_test)


# ==================================================
# 7. EVALUATE MODEL
# ==================================================

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n========== MODEL PERFORMANCE ==========")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")


# ==================================================
# 8. DISPLAY ACTUAL VS PREDICTED
# ==================================================

results = test[["Month", "Sales"]].copy()

results["Predicted_Sales"] = y_pred

print("\n========== ACTUAL VS PREDICTED ==========")
print(results)


# ==================================================
# 9. PLOT ACTUAL VS PREDICTED
# ==================================================

plt.figure(figsize=(12, 6))

plt.plot(
    train["Month"],
    train["Sales"],
    marker="o",
    label="Training Data"
)

plt.plot(
    test["Month"],
    test["Sales"],
    marker="o",
    label="Actual Sales"
)

plt.plot(
    test["Month"],
    y_pred,
    marker="o",
    label="Predicted Sales"
)

plt.title("Linear Regression Sales Forecast")
plt.xlabel("Month")
plt.ylabel("Sales")

plt.legend()
plt.grid(True)

plt.tight_layout()


# ==================================================
# 10. SAVE GRAPH
# ==================================================

output_path = Path(
    r"C:\Users\ravee\OneDrive\Dokumen\sales-analytics-forecasting\images\linear_regression_forecast.png"
)

plt.savefig(output_path)

print("\nForecast graph saved successfully!")
print(f"Saved to: {output_path}")

plt.show()