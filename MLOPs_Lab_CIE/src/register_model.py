import json
import mlflow
import mlflow.sklearn

# 🔥 Get runs ONLY from correct experiment
runs = mlflow.search_runs(
    experiment_names=["optiscan-diagnosis-time-min"],
    order_by=["metrics.rmse ASC"]
)

# Get best run
best_run = runs.iloc[0]
run_id = best_run.run_id

# Model URI
model_uri = f"runs:/{run_id}/model"

# Register model
model_name = "optiscan-diagnosis-time-min-predictor"
result = mlflow.register_model(model_uri, model_name)

# Save JSON
with open("results/step3_s6.json", "w") as f:
    json.dump({
        "registered_model_name": model_name,
        "version": result.version,
        "run_id": run_id,
        "source_metric": "rmse",
        "source_metric_value": best_run["metrics.rmse"]
    }, f, indent=4)

print("Task 3 Completed")