import pandas as pd

# ==============================
# 1. LOAD DATA
# ==============================

file_path = r"C:\Users\ravee\OneDrive\Dokumen\sales-analytics-forecasting\data\superstore.csv.csv"

df = pd.read_csv(file_path)

print("Original Shape:", df.shape)


# ==============================
# 2. CONVERT DATE COLUMNS
# ==============================

df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
df["Ship Date"] = pd.to_datetime(df["Ship Date"], dayfirst=True)


# ==============================
# 3. CHECK MISSING VALUES
# ==============================

print("\nMissing Values:")
print(df.isnull().sum())


# ==============================
# 4. CHECK DUPLICATES
# ==============================

print("\nDuplicate Rows:", df.duplicated().sum())


# ==============================
# 5. CHECK DATA TYPES
# ==============================

print("\nData Types:")
print(df.dtypes)


# ==============================
# 6. SAVE CLEANED DATA
# ==============================

output_path = r"C:\Users\ravee\OneDrive\Dokumen\sales-analytics-forecasting\data\data_cleaned.csv.csv"

df.to_csv(output_path, index=False)

print("\nCleaned dataset saved successfully!")
print("Final Shape:", df.shape)