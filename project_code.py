import os
# 1. Import libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Create folder to save charts
os.makedirs("output_charts", exist_ok=True)

# 2. Load data
df = pd.read_csv("weather_dataset.csv")

# 3. Inspect data
print("--- First 5 Rows ---")
print(df.head())
print("\n--- Dataset Info & Shape ---")
print(f"Shape: {df.shape}")
print(df.info())
print("\n--- Summary Statistics ---")
print(df.describe())

# 4. Clean data
print("\n--- Missing Values Before Cleaning ---")
print(df.isnull().sum())

# Fill missing numeric values with column mean and drop duplicates
df["Temperature_C"] = df["Temperature_C"].fillna(df["Temperature_C"].mean())
df["Rainfall_mm"] = df["Rainfall_mm"].fillna(0)
df.drop_duplicates(inplace=True)

# Convert Date column to datetime format
df["Date"] = pd.to_datetime(df["Date"])

# 5. Analyse data
# Q1: Average temperature and total rainfall by city
city_summary = df.groupby("City")[
    ["Temperature_C", "Humidity_Pct", "Rainfall_mm"]
].mean()
print("\n--- Average Weather Metrics by City ---")
print(city_summary)

# Hottest and wettest days
hottest_day = df.loc[df["Temperature_C"].idxmax()]
print(
    f"\nHottest Record: {hottest_day['City']} on"
    f" {hottest_day['Date'].date()} ({hottest_day['Temperature_C']}°C)"
)

# Count of weather conditions
condition_counts = df["Weather_Condition"].value_counts()
print("\n--- Weather Condition Frequency ---")
print(condition_counts)

# 6. Visualise data (4 meaningful charts)
sns.set_theme(style="whitegrid")

# Chart 1: Line Plot - Temperature Trend Over Time
plt.figure(figsize=(10, 5))
sns.lineplot(
    data=df, x="Date", y="Temperature_C", hue="City", marker="o"
)
plt.title("Daily Temperature Trend by City")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("output_charts/1_temp_trend.png")
plt.show()

# Chart 2: Bar Chart - Average Rainfall by City
plt.figure(figsize=(8, 5))
avg_rain = df.groupby("City")["Rainfall_mm"].mean().reset_index()
sns.barplot(
    data=avg_rain, x="City", y="Rainfall_mm", palette="Blues_d"
)
plt.title("Average Rainfall by City")
plt.xlabel("City")
plt.ylabel("Average Rainfall (mm)")
plt.tight_layout()
plt.savefig("output_charts/2_avg_rainfall.png")
plt.show()

# Chart 3: Scatter Plot - Temperature vs Humidity
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Temperature_C",
    y="Humidity_Pct",
    hue="Weather_Condition",
    s=80,
)
plt.title("Temperature vs. Humidity across Weather Conditions")
plt.xlabel("Temperature (°C)")
plt.ylabel("Humidity (%)")
plt.tight_layout()
plt.savefig("output_charts/3_temp_vs_humidity.png")
plt.show()

# Chart 4: Pie Chart - Distribution of Weather Conditions
plt.figure(figsize=(7, 7))
plt.pie(
    condition_counts,
    labels=condition_counts.index,
    autopct="%1.1f%%",
    startangle=140,
)
plt.title("Proportion of Weather Conditions")
plt.tight_layout()
plt.savefig("output_charts/4_weather_distribution.png")
plt.show()