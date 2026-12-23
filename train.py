
import numpy as np
import pandas as pd

# Load dataset
df = pd.read_csv("Food_Delivery_Times.csv")

# Remove unnecessary spaces from column names
df.columns = df.columns.str.strip()

# Select input and output columns
NUMERIC = [
    "Distance_km",
    "Preparation_Time_min"
]

CATEGORICAL = [
    "Weather",
    "Traffic_Level"
]

X = df[NUMERIC + CATEGORICAL]
y = df["Delivery_Time_min"]

# Split dataset
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Import libraries
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Numerical preprocessing
numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())
])

# Categorical preprocessing
categorical = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocess = ColumnTransformer([
    ("numeric", numeric, NUMERIC),
    ("categorical", categorical, CATEGORICAL)
])

# Regression model
model = Pipeline([
    ("preprocess", preprocess),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

# Train model
model.fit(X_train, y_train)

# Prediction
predicted = model.predict(X_test)

# Evaluation
print(f"MAE:  {mean_absolute_error(y_test, predicted):.2f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, predicted)):.2f}")
print(f"R2 Score: {r2_score(y_test, predicted):.4f}")

# Save model
import joblib

joblib.dump(model, "food-delivery-model.joblib")

print("Saved model: food-delivery-model.joblib")