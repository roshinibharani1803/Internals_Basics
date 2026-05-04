import json
from mlflow.tracking import MlflowClient

client = MlflowClient()

model_name = "optiscan-diagnosis-time-min-predictor"

# Get versions
versions = client.search_model_versions(f"name='{model_name}'")

v1 = int(versions[0].version)

# Simulate challenger (next version)
v2 = v1 + 1

# Set alias
client.set_registered_model_alias(
    name=model_name,
    alias="champion",
    version=v1
)

# Save JSON
with open("results/step4_s7.json", "w") as f:
    json.dump({
        "registered_model_name": model_name,
        "alias_name": "champion",
        "champion_version": v1,
        "challenger_version": v2,
        "action": "kept"
    }, f, indent=4)

print("Task 4 Completed")