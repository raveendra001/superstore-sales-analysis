
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "sales_features.csv"
OUTPUT_PATH = BASE_DIR / "data" / "final_forecast_predictions.csv"
IMAGE_PATH = BASE_DIR / "images" / "actual_vs_predicted.png"

# Load feature dataset
df = pd.read_csv(DATA_PATH)

df["Month"] = pd.to_datetime(df["Month"])

features = [
    "Month_Number",
    "Lag_1",
    "Lag_3",
    "Lag_12",
    "Rolling_Mean_3",
    "Rolling_Mean_6"
]

# Remove rows with missing feature values
df = df.dropna(subset=features + ["Sales"]).reset_index(drop=True)

# Last 4 months for testing
train = df.iloc[:-4].copy()
test = df.iloc[-4:].copy()

X_train = train[features]
y_train = train["Sales"]

X_test = test[features]
y_test = test["Sales"]

# Train Random Forest model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=4,
    min_samples_leaf=2,
    random_state=42
)

model.fit(X_train, y_train)

# Predict sales
predictions = model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("FINAL FORECAST RESULTS")
print("----------------------")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

# Create prediction results
results = pd.DataFrame({
    "Month": test["Month"].values,
    "Actual_Sales": y_test.values,
    "Predicted_Sales": predictions
})

results["Error"] = (
    results["Actual_Sales"] - results["Predicted_Sales"]
)

results.to_csv(OUTPUT_PATH, index=False)

print("\nActual vs Predicted:")
print(results.to_string(index=False))

# Plot actual and predicted sales
plt.figure(figsize=(12, 6))

plt.plot(
    train["Month"],
    train["Sales"],
    label="Historical Sales",
    marker="o"
)

plt.plot(
    test["Month"],
    test["Sales"],
    label="Actual Sales",
    marker="o"
)

plt.plot(
    test["Month"],
    predictions,
    label="Predicted Sales",
    marker="o",
    linestyle="--"
)

plt.title("Superstore Sales: Actual vs Predicted")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()

IMAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(IMAGE_PATH, dpi=300)
plt.show()

print(f"\nPrediction file saved: {OUTPUT_PATH}")
print(f"Graph saved: {IMAGE_PATH}")
