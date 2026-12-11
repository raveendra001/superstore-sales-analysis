
from pathlib import Path
import pandas as pd

# 1. LOAD DATA

project_path = Path(__file__).resolve().parents[1]

data_path = project_path / "data" / "monthly_sales.csv"

df = pd.read_csv(data_path)

df["Month"] = pd.to_datetime(df["Month"])

df = df.sort_values("Month").reset_index(drop=True)


# 2. CREATE TIME FEATURES

df["Month_Number"] = range(1, len(df) + 1)

df["Month"] = pd.to_datetime(df["Month"])

df["Month_Name"] = df["Month"].dt.month_name()


# 3. CREATE LAG FEATURES

df["Lag_1"] = df["Sales"].shift(1)

df["Lag_3"] = df["Sales"].shift(3)

df["Lag_12"] = df["Sales"].shift(12)


# 4. CREATE ROLLING MEAN FEATURES

df["Rolling_Mean_3"] = (
    df["Sales"].shift(1).rolling(window=3).mean()
)

df["Rolling_Mean_6"] = (
    df["Sales"].shift(1).rolling(window=6).mean()
)


# 5. DISPLAY RESULTS

print("\n========== FEATURE ENGINEERING ==========")

print(df.head(15).to_string(index=False))


# 6. CHECK MISSING VALUES

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())


# 7. SAVE FEATURE ENGINEERED DATA

output_path = project_path / "data" / "sales_features.csv"

df.to_csv(output_path, index=False)

print("\nFeature engineered dataset saved successfully!")

print(f"Saved to: {output_path}")

print("\nDataset Shape:", df.shape)
