
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Superstore Sales Analytics",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

# --------------------------------
# LOAD DATA
# --------------------------------

@st.cache_data
def load_data():
    sales = pd.read_csv(DATA_DIR / "data_cleaned.csv")
    forecast = pd.read_csv(
        DATA_DIR / "final_forecast_predictions.csv"
    )

    sales["Order Date"] = pd.to_datetime(sales["Order Date"])
    forecast["Month"] = pd.to_datetime(forecast["Month"])

    return sales, forecast


df, forecast = load_data()

# --------------------------------
# DASHBOARD HEADER
# --------------------------------

st.title("📊 Superstore Sales Analytics Dashboard")
st.markdown(
    "Analyze sales performance, customer segments, "
    "regions and forecasting results."
)

st.divider()

# --------------------------------
# SIDEBAR FILTERS
# --------------------------------

st.sidebar.header("🔎 Dashboard Filters")

min_date = df["Order Date"].min().date()
max_date = df["Order Date"].max().date()

date_range = st.sidebar.date_input(
    "Select Order Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

categories = sorted(df["Category"].dropna().unique())

selected_categories = st.sidebar.multiselect(
    "Select Category",
    categories,
    default=categories
)

regions = sorted(df["Region"].dropna().unique())

selected_regions = st.sidebar.multiselect(
    "Select Region",
    regions,
    default=regions
)

segments = sorted(df["Segment"].dropna().unique())

selected_segments = st.sidebar.multiselect(
    "Select Customer Segment",
    segments,
    default=segments
)

# --------------------------------
# FILTER DATA
# --------------------------------

filtered = df[
    (df["Order Date"].dt.date >= start_date) &
    (df["Order Date"].dt.date <= end_date) &
    (df["Category"].isin(selected_categories)) &
    (df["Region"].isin(selected_regions)) &
    (df["Segment"].isin(selected_segments))
].copy()

if filtered.empty:
    st.warning("No data available for the selected filters.")
    st.stop()

# --------------------------------
# KPI METRICS
# --------------------------------

total_sales = filtered["Sales"].sum()
average_sales = filtered["Sales"].mean()
total_orders = filtered["Order ID"].nunique()
total_customers = filtered["Customer ID"].nunique()

st.subheader("📌 Key Performance Indicators")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Sales", f"${total_sales:,.2f}")
c2.metric("Average Order Value", f"${total_sales / total_orders:,.2f}" if total_orders else "$0")
c3.metric("Total Orders", f"{total_orders:,}")
c4.metric("Total Customers", f"{total_customers:,}")

st.divider()

# --------------------------------
# MONTHLY SALES TREND
# --------------------------------

st.subheader("📈 Monthly Sales Trend")

monthly = (
    filtered.assign(
        Month=filtered["Order Date"].dt.to_period("M").dt.to_timestamp()
    )
    .groupby("Month", as_index=False)["Sales"]
    .sum()
)

fig_monthly = px.line(
    monthly,
    x="Month",
    y="Sales",
    markers=True,
    title="Monthly Sales Performance"
)

fig_monthly.update_layout(
    hovermode="x unified",
    yaxis_title="Sales ($)",
    xaxis_title="Month"
)

st.plotly_chart(fig_monthly, use_container_width=True)

# --------------------------------
# CATEGORY AND REGION ANALYSIS
# --------------------------------

st.divider()
st.subheader("📊 Category and Region Analysis")

col1, col2 = st.columns(2)

with col1:
    category_sales = (
        filtered.groupby("Category", as_index=False)["Sales"]
        .sum()
        .sort_values("Sales", ascending=False)
    )

    fig_category = px.bar(
        category_sales,
        x="Category",
        y="Sales",
        color="Category",
        title="Sales by Category"
    )

    st.plotly_chart(fig_category, use_container_width=True)

with col2:
    region_sales = (
        filtered.groupby("Region", as_index=False)["Sales"]
        .sum()
        .sort_values("Sales", ascending=False)
    )

    fig_region = px.bar(
        region_sales,
        x="Region",
        y="Sales",
        color="Region",
        title="Sales by Region"
    )

    st.plotly_chart(fig_region, use_container_width=True)

# --------------------------------
# SUB-CATEGORY ANALYSIS
# --------------------------------

st.divider()
st.subheader("📦 Sub-Category Performance")

subcategory = (
    filtered.groupby("Sub-Category", as_index=False)["Sales"]
    .sum()
    .sort_values("Sales", ascending=False)
)

fig_subcategory = px.bar(
    subcategory,
    x="Sales",
    y="Sub-Category",
    orientation="h",
    title="Sales by Sub-Category"
)

st.plotly_chart(fig_subcategory, use_container_width=True)

# --------------------------------
# CUSTOMER SEGMENT ANALYSIS
# --------------------------------

st.subheader("👥 Customer Segment Analysis")

segment_sales = (
    filtered.groupby("Segment", as_index=False)["Sales"]
    .sum()
)

fig_segment = px.pie(
    segment_sales,
    names="Segment",
    values="Sales",
    title="Sales Contribution by Segment",
    hole=0.4
)

st.plotly_chart(fig_segment, use_container_width=True)

# --------------------------------
# FORECAST ANALYSIS
# --------------------------------

st.divider()
st.subheader("🤖 Sales Forecast Analysis")

f1, f2 = st.columns(2)

mae = mean_absolute_error(
    forecast["Actual_Sales"],
    forecast["Predicted_Sales"]
)

rmse = np.sqrt(
    mean_squared_error(
        forecast["Actual_Sales"],
        forecast["Predicted_Sales"]
    )
)

f1.metric("Forecast MAE", f"${mae:,.2f}")
f2.metric("Forecast RMSE", f"${rmse:,.2f}")

fig_forecast = px.line(
    forecast,
    x="Month",
    y=["Actual_Sales", "Predicted_Sales"],
    markers=True,
    title="Actual vs Predicted Sales"
)

fig_forecast.update_layout(
    xaxis_title="Month",
    yaxis_title="Sales ($)",
    hovermode="x unified"
)

st.plotly_chart(fig_forecast, use_container_width=True)

# --------------------------------
# FORECAST RESULTS TABLE
# --------------------------------

st.subheader("📋 Forecast Results")

st.dataframe(
    forecast,
    use_container_width=True,
    hide_index=True
)

# --------------------------------
# DOWNLOAD DATA
# --------------------------------

st.divider()
st.subheader("📥 Download Reports")

csv_data = filtered.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Sales Data",
    data=csv_data,
    file_name="filtered_superstore_sales.csv",
    mime="text/csv"
)

forecast_csv = forecast.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Forecast Results",
    data=forecast_csv,
    file_name="sales_forecast_results.csv",
    mime="text/csv"
)

st.caption("Superstore Sales Analytics & Forecasting | Built with Python, Pandas, Plotly and Streamlit")
