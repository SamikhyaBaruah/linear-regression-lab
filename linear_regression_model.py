"""
linear_regression_model.py
----------------------------
Aim: Build and evaluate a Linear Regression model to predict daily
ice cream sales based on temperature, foot traffic, and weekend flag.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("icecream_sales.csv")
print("First 5 rows:\n", df.head())
print("\nDataset shape:", df.shape)
print("\nSummary statistics:\n", df.describe())

X = df[["Temperature_C", "FootTraffic", "IsWeekend"]]
y = df["IceCreamSales"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"\nMAE:  {mae:.2f}")
print(f"MSE:  {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")

print("\nCoefficients:")
for feat, coef in zip(X.columns, model.coef_):
    print(f"  {feat}: {coef:.3f}")
print(f"Intercept: {model.intercept_:.3f}")

# Actual vs Predicted plot
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred, alpha=0.7, color="teal")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Ice Cream Sales")
plt.tight_layout()
plt.savefig("output_actual_vs_predicted.png", dpi=150)
plt.close()

# Regression line: Temperature vs Sales
plt.figure(figsize=(7,5))
plt.scatter(df["Temperature_C"], df["IceCreamSales"], alpha=0.5, color="orange", label="Data")
z = np.polyfit(df["Temperature_C"], df["IceCreamSales"], 1)
xs = np.linspace(df["Temperature_C"].min(), df["Temperature_C"].max(), 100)
plt.plot(xs, np.poly1d(z)(xs), color="red", label="Trend line")
plt.xlabel("Temperature (C)")
plt.ylabel("Ice Cream Sales")
plt.title("Temperature vs Ice Cream Sales")
plt.legend()
plt.tight_layout()
plt.savefig("output_temperature_vs_sales.png", dpi=150)
plt.close()

# Residual plot
residuals = y_test - y_pred
plt.figure(figsize=(7,5))
plt.scatter(y_pred, residuals, alpha=0.7, color="purple")
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted Sales")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.tight_layout()
plt.savefig("output_residuals.png", dpi=150)
plt.close()

print("\nSaved: output_actual_vs_predicted.png, output_temperature_vs_sales.png, output_residuals.png")
