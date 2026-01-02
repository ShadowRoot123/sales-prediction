import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# 1. Load and Process Data
print("Loading data...")
try:
    df = pd.read_csv('retail_sales.csv')
except FileNotFoundError:
    print("Error: retail_sales.csv not found. Please run generate_data.py first.")
    exit()

# Convert date to datetime
df['date'] = pd.to_datetime(df['date'])

# Extract features
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month
df['day'] = df['date'].dt.day
df['day_of_week'] = df['date'].dt.dayofweek

# Feature selection
features = ['store', 'product', 'year', 'month', 'day', 'day_of_week']
target = 'sales'

X = df[features]
y = df[target]

# Split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Train Models
print("Training Linear Regression...")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_preds = lr_model.predict(X_test)

print("Training Random Forest Regressor...")
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

# 3. Model Evaluation
metrics = {}

def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n{name} Performance:")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"Accuracy (R2 Score): {r2:.4f}")
    
    return mae, rmse, r2

lr_mae, lr_rmse, lr_r2 = evaluate("Linear Regression", y_test, lr_preds)
rf_mae, rf_rmse, rf_r2 = evaluate("Random Forest", y_test, rf_preds)

metrics['Linear Regression'] = {'MAE': lr_mae, 'RMSE': lr_rmse, 'R2': lr_r2}
metrics['Random Forest'] = {'MAE': rf_mae, 'RMSE': rf_rmse, 'R2': rf_r2}

import json
with open('model_metrics.json', 'w') as f:
    json.dump(metrics, f)
print("Model metrics saved to 'model_metrics.json'")

# Compare and Select Best Model
if rf_rmse < lr_rmse:
    print("\nBest Model: Random Forest")
    best_model = rf_model
else:
    print("\nBest Model: Linear Regression")
    best_model = lr_model

# 4. Save Models
joblib.dump(lr_model, 'linear_regression_model.pkl')
joblib.dump(rf_model, 'random_forest_model.pkl')
print("Models saved: 'linear_regression_model.pkl' and 'random_forest_model.pkl'")

# Save a sample of data for the UI to show trends
df.sample(100).to_csv('sample_data.csv', index=False)
print("Sample data saved for UI visualization.")
