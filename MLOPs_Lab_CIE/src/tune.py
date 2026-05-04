import json
import mlflow
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.metrics import mean_absolute_error

# ---------------------------
# Load Data
# ---------------------------
df = pd.read_csv("data/training_data.csv")

X = df[["patient_age", "scan_resolution_dpi", "is_dilated", "symptom_severity"]]
y = df["diagnosis_time_min"]

# ---------------------------
# Train-Test Split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# Hyperparameter Space
# ---------------------------
param_dist = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 7, 15],
    "min_samples_split": [2, 4]
}

# ---------------------------
# Model
# ---------------------------
model = RandomForestRegressor(random_state=42)

# ---------------------------
# MLflow Setup
# ---------------------------
mlflow.set_experiment("optiscan-diagnosis-time-min")

with mlflow.start_run(run_name="tuning-optiscan"):

    # ---------------------------
    # Random Search
    # ---------------------------
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_dist,
        n_iter=5,
        cv=5,
        scoring="neg_mean_absolute_error",
        random_state=42
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    # ---------------------------
    # Evaluation
    # ---------------------------
    preds = best_model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)

    # ---------------------------
    # Optional MLflow Logging
    # ---------------------------
    mlflow.log_params(search.best_params_)
    mlflow.log_metric("best_mae", mae)
    mlflow.log_metric("best_cv_mae", -search.best_score_)

    # ---------------------------
    # Save JSON (VERY IMPORTANT)
    # ---------------------------
    with open("results/step2_s2.json", "w") as f:
        json.dump({
            "search_type": "random",
            "n_folds": 5,
            "total_trials": 5,
            "best_params": search.best_params_,
            "best_mae": mae,
            "best_cv_mae": -search.best_score_,
            "parent_run_name": "tuning-optiscan"
        }, f, indent=4)

print("Task 2 Completed")