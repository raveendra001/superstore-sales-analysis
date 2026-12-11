import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. LOAD CLEANED DATASET
# ==========================================

file_path = r"C:\Users\ravee\OneDrive\Dokumen\sales-analytics-forecasting\data\data_cleaned.csv.csv"
df = pd.read_csv(file_path)

# Convert dates again because CSV stores them as text
df["Order Date"] = pd.to_datetime(df["Order Date"])
df["Ship Date"] = pd.to_datetime(df["Ship Date"])

print("Dataset loaded successfully!")
print("Shape:", df.shape)


# ==========================================
# 2. BASIC STATISTICS
# ==========================================

print("\n========== BASIC STATISTICS ==========")

print("Total Sales:", round(df["Sales"].sum(), 2))
print("Average Sales:", round(df["Sales"].mean(), 2))
print("Minimum Sales:", round(df["Sales"].min(), 2))
print("Maximum Sales:", round(df["Sales"].max(), 2))


# ==========================================
# 3. SALES BY CATEGORY
# ==========================================

category_sales = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)

print("\n========== SALES BY CATEGORY ==========")
print(category_sales)

plt.figure(figsize=(8, 5))
category_sales.plot(kind="bar")
plt.title("Sales by Category")
plt.xlabel("Category")
plt.ylabel("Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# ==========================================
# 4. SALES BY REGION
# ==========================================

region_sales = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)

print("\n========== SALES BY REGION ==========")
print(region_sales)

plt.figure(figsize=(8, 5))
region_sales.plot(kind="bar")
plt.title("Sales by Region")
plt.xlabel("Region")
plt.ylabel("Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# ==========================================
# 5. SALES BY SEGMENT
# ==========================================

segment_sales = df.groupby("Segment")["Sales"].sum().sort_values(ascending=False)

print("\n========== SALES BY SEGMENT ==========")
print(segment_sales)

plt.figure(figsize=(8, 5))
segment_sales.plot(kind="bar")
plt.title("Sales by Customer Segment")
plt.xlabel("Segment")
plt.ylabel("Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# ==========================================
# 6. TOP 10 STATES
# ==========================================

state_sales = df.groupby("State")["Sales"].sum().sort_values(ascending=False).head(10)

print("\n========== TOP 10 STATES ==========")
print(state_sales)

plt.figure(figsize=(10, 6))
state_sales.sort_values().plot(kind="barh")
plt.title("Top 10 States by Sales")
plt.xlabel("Sales")
plt.ylabel("State")
plt.tight_layout()
plt.show()


# ==========================================
# 7. TOP 10 PRODUCTS
# ==========================================

product_sales = (
    df.groupby("Product Name")["Sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\n========== TOP 10 PRODUCTS ==========")
print(product_sales)

plt.figure(figsize=(10, 6))
product_sales.sort_values().plot(kind="barh")
plt.title("Top 10 Products by Sales")
plt.xlabel("Sales")
plt.ylabel("Product")
plt.tight_layout()
plt.show()


# ==========================================
# 8. SALES BY YEAR
# ==========================================

df["Year"] = df["Order Date"].dt.year

year_sales = df.groupby("Year")["Sales"].sum()

print("\n========== SALES BY YEAR ==========")
print(year_sales)

plt.figure(figsize=(8, 5))
year_sales.plot(kind="line", marker="o")
plt.title("Sales Trend by Year")
plt.xlabel("Year")
plt.ylabel("Sales")
plt.grid(True)
plt.tight_layout()
plt.show()


# ==========================================
# 9. SALES BY MONTH
# ==========================================

df["Month"] = df["Order Date"].dt.month

monthly_sales = df.groupby("Month")["Sales"].sum()

print("\n========== SALES BY MONTH ==========")
print(monthly_sales)

plt.figure(figsize=(10, 5))
monthly_sales.plot(kind="line", marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.xticks(range(1, 13))
plt.grid(True)
plt.tight_layout()
plt.show()


# ==========================================
# 10. SALES BY SUB-CATEGORY
# ==========================================

subcategory_sales = (
    df.groupby("Sub-Category")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

print("\n========== SALES BY SUB-CATEGORY ==========")
print(subcategory_sales)

plt.figure(figsize=(10, 6))
subcategory_sales.plot(kind="bar")
plt.title("Sales by Sub-Category")
plt.xlabel("Sub-Category")
plt.ylabel("Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


print("\n========== EDA COMPLETED ==========")