import os
import json
import mlflow
import mlflow.sklearn   # 🔥 IMPORTANT (ADD THIS)
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Paths
DATA_PATH = "data/training_data.csv"
RESULT_PATH = "results/step1_s1.json"

# Load data
df = pd.read_csv(DATA_PATH)

# Features and target
X = df[["patient_age","scan_resolution_dpi","is_dilated","symptom_severity"]]
y = df["diagnosis_time_min"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# MLflow experiment
mlflow.set_experiment("optiscan-diagnosis-time-min")

models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge()
}

results = []

best_rmse = float("inf")
best_model = ""

for name, model in models.items():
    with mlflow.start_run(run_name=name):

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        mlflow.log_param("model_name", name)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)

        mlflow.set_tag("priority", "high")

        # 🔥 THIS IS THE FIX (VERY IMPORTANT)
        mlflow.sklearn.log_model(model, artifact_path="model")

        results.append({
            "name": name,
            "mae": mae,
            "rmse": rmse,
            "r2": r2
        })

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = name

os.makedirs("results", exist_ok=True)

with open(RESULT_PATH, "w") as f:
    json.dump({
        "experiment_name": "optiscan-diagnosis-time-min",
        "models": results,
        "best_model": best_model,
        "best_metric_name": "rmse",
        "best_metric_value": best_rmse
    }, f, indent=4)

print("Task 1 Completed")