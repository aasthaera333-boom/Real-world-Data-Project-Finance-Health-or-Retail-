"""
Real-World Data Project: Retail Sales Analysis & Forecasting
================================================================
Domain: Retail
Dataset: 3 years of daily sales across 3 stores and 5 product categories
Goal: End-to-end analysis -> uncover trends/seasonality -> forecast future sales

Pipeline:
1. Load & inspect data
2. Exploratory Data Analysis (trends, seasonality, store/category performance)
3. Feature engineering for time-series forecasting
4. Train/test split (time-based, not random — critical for time series)
5. Train Linear Regression + Random Forest forecasting models
6. Evaluate with RMSE, MAE, R²
7. Visualize results
8. Summarize business conclusions

Run with: python3 retail_analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 150

# ----------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------
print("=" * 65)
print("STEP 1: Loading retail sales data")
print("=" * 65)

df = pd.read_csv("retail_sales.csv", parse_dates=["date"])
print(f"Shape: {df.shape}")
print(df.head())
print(f"\nDate range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"Stores: {df['store'].unique().tolist()}")
print(f"Categories: {df['category'].unique().tolist()}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nTotal revenue across all data: ${df['revenue'].sum():,.0f}")

# ----------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# ----------------------------------------------------------------------
print("\n" + "=" * 65)
print("STEP 2: Exploratory Data Analysis")
print("=" * 65)

# Aggregate to daily total revenue (across all stores/categories) for time series view
daily = df.groupby("date")["revenue"].sum().reset_index()
daily["year"] = daily["date"].dt.year
daily["month"] = daily["date"].dt.month
daily["day_of_week"] = daily["date"].dt.dayofweek

print("\n--- Revenue by store ---")
by_store = df.groupby("store")["revenue"].sum().sort_values(ascending=False)
print(by_store.apply(lambda x: f"${x:,.0f}"))

print("\n--- Revenue by category ---")
by_category = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
print(by_category.apply(lambda x: f"${x:,.0f}"))

print("\n--- Revenue by year ---")
df["year"] = df["date"].dt.year
by_year = df.groupby("year")["revenue"].sum()
print(by_year.apply(lambda x: f"${x:,.0f}"))
yoy_growth = (by_year.iloc[-1] / by_year.iloc[0] - 1) * 100 if len(by_year) > 1 else 0

print("\n--- Average revenue by day of week ---")
df["day_of_week"] = df["date"].dt.day_name()
by_dow = df.groupby("day_of_week")["revenue"].mean().reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
)
print(by_dow.apply(lambda x: f"${x:,.0f}"))

print("\n--- Average revenue by month ---")
df["month_name"] = df["date"].dt.month_name()
by_month = df.groupby(df["date"].dt.month)["revenue"].mean()
print(by_month.apply(lambda x: f"${x:,.0f}"))

# Correlation between units sold, price, and revenue
print("\n--- Correlation matrix ---")
corr = df[["units_sold", "unit_price", "revenue"]].corr().round(3)
print(corr)

# ----------------------------------------------------------------------
# 3. EDA VISUALIZATIONS
# ----------------------------------------------------------------------
print("\nGenerating EDA visualizations...")

# 3a. Daily revenue time series with 30-day rolling average
daily_sorted = daily.sort_values("date")
daily_sorted["rolling_30"] = daily_sorted["revenue"].rolling(30).mean()

plt.figure(figsize=(12, 5))
plt.plot(daily_sorted["date"], daily_sorted["revenue"], alpha=0.3, color="#1f77b4", label="Daily revenue")
plt.plot(daily_sorted["date"], daily_sorted["rolling_30"], color="#d62728", linewidth=2, label="30-day rolling avg")
plt.title("Daily Total Revenue Over Time (All Stores & Categories)")
plt.xlabel("Date")
plt.ylabel("Revenue ($)")
plt.legend()
plt.tight_layout()
plt.savefig("retail_revenue_timeseries.png")
plt.close()

# 3b. Revenue by store and category (heatmap)
pivot = df.pivot_table(index="store", columns="category", values="revenue", aggfunc="sum")
plt.figure(figsize=(9, 5))
sns.heatmap(pivot / 1e6, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={"label": "Revenue ($M)"})
plt.title("Total Revenue by Store and Category ($ Millions)")
plt.tight_layout()
plt.savefig("retail_store_category_heatmap.png")
plt.close()

# 3c. Monthly seasonality by category
monthly_cat = df.groupby([df["date"].dt.month, "category"])["revenue"].sum().reset_index()
monthly_cat.columns = ["month", "category", "revenue"]
plt.figure(figsize=(11, 5))
sns.lineplot(data=monthly_cat, x="month", y="revenue", hue="category", marker="o")
plt.title("Monthly Revenue Seasonality by Category")
plt.xlabel("Month")
plt.ylabel("Total Revenue ($)")
plt.xticks(range(1, 13))
plt.legend(title="Category", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig("retail_seasonality_by_category.png")
plt.close()

# 3d. Day-of-week pattern
plt.figure(figsize=(8, 5))
sns.barplot(x=by_dow.index, y=by_dow.values, palette="Blues_d")
plt.title("Average Daily Revenue by Day of Week")
plt.ylabel("Average Revenue ($)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("retail_dow_pattern.png")
plt.close()

# 3e. Category revenue share (bar, sorted)
plt.figure(figsize=(8, 5))
sns.barplot(x=by_category.values, y=by_category.index, palette="viridis")
plt.title("Total Revenue by Category (3-Year Total)")
plt.xlabel("Revenue ($)")
plt.tight_layout()
plt.savefig("retail_category_totals.png")
plt.close()

print("EDA visualizations saved.")

# ----------------------------------------------------------------------
# 4. FEATURE ENGINEERING FOR FORECASTING
# ----------------------------------------------------------------------
print("\n" + "=" * 65)
print("STEP 4: Feature engineering for forecasting")
print("=" * 65)

# We'll forecast daily total revenue (across all stores/categories) using
# time-based features plus lagged revenue (yesterday's, last week's sales).
ts = daily.sort_values("date").reset_index(drop=True).copy()

ts["day_of_week"] = ts["date"].dt.dayofweek
ts["month"] = ts["date"].dt.month
ts["day_of_year"] = ts["date"].dt.dayofyear
ts["is_weekend"] = (ts["day_of_week"] >= 5).astype(int)
ts["days_since_start"] = (ts["date"] - ts["date"].min()).dt.days  # captures trend

# Lag features: revenue from 1, 7, and 14 days ago
ts["lag_1"] = ts["revenue"].shift(1)
ts["lag_7"] = ts["revenue"].shift(7)
ts["lag_14"] = ts["revenue"].shift(14)
# Rolling average of past 7 days (excluding current day)
ts["rolling_mean_7"] = ts["revenue"].shift(1).rolling(7).mean()

ts = ts.dropna().reset_index(drop=True)
print(f"Feature set shape after engineering: {ts.shape}")

feature_cols = [
    "day_of_week", "month", "day_of_year", "is_weekend",
    "days_since_start", "lag_1", "lag_7", "lag_14", "rolling_mean_7",
]
X = ts[feature_cols]
y = ts["revenue"]

# ----------------------------------------------------------------------
# 5. TIME-BASED TRAIN/TEST SPLIT
# ----------------------------------------------------------------------
print("\n" + "=" * 65)
print("STEP 5: Train/test split (time-based)")
print("=" * 65)
# Critical for time series: test set must be the most RECENT period,
# never randomly shuffled, or the model would "see the future."
split_idx = int(len(ts) * 0.85)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
test_dates = ts["date"].iloc[split_idx:]

print(f"Training period: {ts['date'].iloc[0].date()} to {ts['date'].iloc[split_idx-1].date()} ({len(X_train)} days)")
print(f"Test period:     {test_dates.iloc[0].date()} to {test_dates.iloc[-1].date()} ({len(X_test)} days)")

# ----------------------------------------------------------------------
# 6. TRAIN FORECASTING MODELS
# ----------------------------------------------------------------------
print("\n" + "=" * 65)
print("STEP 6: Training forecasting models")
print("=" * 65)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    mape = np.mean(np.abs((y_test.values - preds) / y_test.values)) * 100

    results[name] = {"model": model, "preds": preds, "rmse": rmse, "mae": mae, "r2": r2, "mape": mape}

    print(f"\n--- {name} ---")
    print(f"RMSE:  ${rmse:,.0f}")
    print(f"MAE:   ${mae:,.0f}")
    print(f"R²:    {r2:.3f}")
    print(f"MAPE:  {mape:.1f}%")

best_name = max(results, key=lambda n: results[n]["r2"])
print(f"\nBest model by R²: {best_name}")

# ----------------------------------------------------------------------
# 7. FORECAST VISUALIZATIONS
# ----------------------------------------------------------------------
print("\n" + "=" * 65)
print("STEP 7: Forecast visualizations")
print("=" * 65)

# 7a. Actual vs predicted over the test period, both models
plt.figure(figsize=(12, 5))
plt.plot(test_dates, y_test.values, label="Actual revenue", color="black", linewidth=2)
colors = {"Linear Regression": "#1f77b4", "Random Forest": "#2ca02c"}
for name, res in results.items():
    plt.plot(test_dates, res["preds"], label=f"{name} forecast (R²={res['r2']:.2f})",
              color=colors[name], linestyle="--", alpha=0.85)
plt.title("Actual vs Forecasted Daily Revenue (Test Period)")
plt.xlabel("Date")
plt.ylabel("Revenue ($)")
plt.legend()
plt.tight_layout()
plt.savefig("retail_forecast_vs_actual.png")
plt.close()

# 7b. Residuals plot for best model
best_preds = results[best_name]["preds"]
residuals = y_test.values - best_preds
plt.figure(figsize=(8, 5))
plt.scatter(best_preds, residuals, alpha=0.5, color="#2ca02c")
plt.axhline(0, color="red", linestyle="--")
plt.title(f"Residuals vs Predicted Values ({best_name})")
plt.xlabel("Predicted Revenue ($)")
plt.ylabel("Residual ($)")
plt.tight_layout()
plt.savefig("retail_residuals.png")
plt.close()

# 7c. Feature importance (Random Forest)
rf_model = results["Random Forest"]["model"]
importance = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values()
plt.figure(figsize=(8, 5))
importance.plot(kind="barh", color="#2ca02c")
plt.title("Feature Importance for Revenue Forecasting (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("retail_feature_importance.png")
plt.close()

print("Forecast visualizations saved.")

# ----------------------------------------------------------------------
# 8. BUSINESS CONCLUSIONS (printed summary)
# ----------------------------------------------------------------------
print("\n" + "=" * 65)
print("STEP 8: Key conclusions")
print("=" * 65)
top_store = by_store.idxmax()
top_category = by_category.idxmax()
best_dow = by_dow.idxmax()
print(f"- Top performing store: {top_store} (${by_store.max():,.0f} total revenue)")
print(f"- Top performing category: {top_category} (${by_category.max():,.0f} total revenue)")
print(f"- Strongest day of week: {best_dow} (${by_dow.max():,.0f} avg daily revenue)")
print(f"- Revenue growth from {by_year.index[0]} to {by_year.index[-1]}: {yoy_growth:.1f}%")
print(f"- Best forecasting model: {best_name} (R²={results[best_name]['r2']:.3f}, MAPE={results[best_name]['mape']:.1f}%)")

