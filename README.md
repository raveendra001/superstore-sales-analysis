# superstore sales analysis and forecasting

## Project Overview

This project focuses on analyzing Superstore sales data and forecasting monthly sales using Python, Machine Learning, and Streamlit.

The goal is to identify sales trends, understand category and regional performance, and build a dashboard that presents meaningful business insights.

## Objectives

- Clean and preprocess sales data.
- Perform Exploratory Data Analysis (EDA).
- Analyze monthly sales trends.
- Compare sales across categories, regions, and customer segments.
- Build machine learning models for sales forecasting.
- Evaluate forecasting performance.
- Develop an interactive Streamlit dashboard.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Plotly
- Streamlit

## Dataset Information

- Total records: 9,800
- Total columns: 18
- Monthly sales history: 48 months
- Period: January 2015 – December 2018

The dataset contains order details, customer information, product categories, regions, order dates, and sales values.

## Project Structure

```text
Superstore-Sales-Analytics/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── data_cleaned.csv
│   ├── monthly_sales.csv
│   ├── sales_features.csv
│   └── final_forecast_predictions.csv
│
├── images/
│   └── actual_vs_predicted.png
│
├── src/
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── monthly_sales.py
│   ├── sales_forecasting.py
│   ├── time_series_validation.py
│   ├── seasonal_forecasting.py
│   ├── feature_engineering.py
│   ├── advanced_forecasting.py
│   └── forecast_visualization.py
│
├── README.md
└── requirements.txt
```

## Exploratory Data Analysis

Key findings:

- Total Sales: 2,261,536.78
- Average Sales per Transaction: 230.77
- Highest-performing category: Technology
- Highest-performing region: West

### Sales by Category

| Category | Total Sales |
|---|---:|
| Technology | 827,455.87 |
| Furniture | 728,658.58 |
| Office Supplies | 705,422.33 |

### Sales by Region

| Region | Total Sales |
|---|---:|
| West | 710,219.68 |
| East | 669,518.73 |
| Central | 492,646.91 |
| South | 389,151.46 |

## Sales Forecasting

Multiple machine learning approaches were evaluated, including:

- Linear Regression
- Random Forest Regressor
- Seasonal Naive Forecasting

Feature engineering included:

- Month Number
- Lag Features (Lag 1, Lag 3, Lag 12)
- Rolling Mean (3 months and 6 months)

TimeSeriesSplit cross-validation was used to evaluate forecasting performance.

### Advanced Forecasting Results

| Model | Mean MAE | Mean RMSE |
|---|---:|---:|
| Linear Regression | 15,803.74 | 18,299.74 |
| Random Forest | 13,444.16 | 16,553.59 |

Random Forest performed better than Linear Regression in this experiment.

**Note:** The advanced validation uses rolling one-step-ahead predictions, where actual previous-period sales are available for subsequent predictions. This is different from forecasting multiple future months in one batch.

## Dashboard Features

The interactive Streamlit dashboard includes:

- Total Sales KPI
- Average Order Value KPI
- Total Orders and Customers
- Monthly Sales Trend
- Category-wise Sales Analysis
- Region-wise Sales Analysis
- Sub-category Sales Analysis
- Customer Segment Distribution
- Actual vs Predicted Sales
- Forecast Evaluation Metrics
- Forecast Results Table
- CSV Download Options
- Date, Category, Region, and Segment Filters

## How to Run the Project

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd superstore-data-analysis
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your browser.

## Key Learnings

- Data cleaning and preprocessing
- Exploratory Data Analysis
- Time-series analysis
- Feature engineering
- Machine learning model evaluation
- Forecasting with time-based validation
- Interactive dashboard development

## Future Improvements

- Experiment with additional forecasting models.
- Improve forecasting accuracy.
- Add more business performance metrics.
- Deploy the dashboard online.

---

**Project:** Superstore Sales Analytics & Forecasting

**Domain:** Data Analytics and Machine Learning
## Dashboard Screenshots

### 1. Dashboard Overview
![Dashboard Overview](images/dashboard_overview.png)

### 2. Sales Analysis
![Sales Analysis](images/sales_forecast_analysis.png)

### 3. Forecast Analysis
![Forecast Analysis](images/forecast_results.png)

### 4. customer segmentation
![customer segmentation](images/customer_segmentation.png)

### 4. monthly sales
![monthly sales](images/monthly_sales.png)
