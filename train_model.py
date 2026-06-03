import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    StackingRegressor
)
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_squared_error

df = pd.read_csv("data/Housing.csv")

categorical_cols = df.select_dtypes(include="object").columns

encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

base_models = [
    ("lr", LinearRegression()),
    ("dt", DecisionTreeRegressor(random_state=42)),
    ("rf", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
]

meta_model = GradientBoostingRegressor()

model = StackingRegressor(
    estimators=base_models,
    final_estimator=meta_model
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

r2 = r2_score(y_test, pred)

rmse = np.sqrt(
    mean_squared_error(y_test, pred)
)

os.makedirs(
    "models",
    exist_ok=True
)

joblib.dump(
    {
        "model": model,
        "encoders": encoders,
        "r2": r2,
        "rmse": rmse,
        "columns": X.columns.tolist()
    },
    "models/stacking_regressor.pkl"
)

print("R2 Score:", r2)
print("RMSE:", rmse)