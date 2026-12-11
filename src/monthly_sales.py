from pathlib import Path
import pandas as pd

# Dataset path
dataset_path = Path(
    r"C:\Users\ravee\OneDrive\Dokumen\sales-analytics-forecasting\data\data_cleaned.csv.csv"
)

# Check if dataset exists
if not dataset_path.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {dataset_path}"
    )

# Read dataset
df = pd.read_csv(dataset_path)

# Convert Order Date to datetime
df["Order Date"] = pd.to_datetime(df["Order Date"])

# Create monthly sales
monthly_sales = (
    df.set_index("Order Date")
      .resample("ME")["Sales"]
      .sum()
      .reset_index()
)

# Rename columns
monthly_sales.columns = ["Month", "Sales"]

# Display results
print("\n========== MONTHLY SALES ==========")
print(monthly_sales)

# Save monthly data in the same data folder
data_dir = dataset_path.parent
output_path = data_dir / "monthly_sales.csv"

monthly_sales.to_csv(output_path, index=False)

print("\nMonthly sales data saved successfully!")
print(f"Saved to: {output_path}")