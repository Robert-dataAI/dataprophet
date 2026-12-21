import os

from mlflow import MlflowClient


# MLflow configuration

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"
)

MODEL_NAME = "DataProphet_RandomForest"

MODEL_VERSION = "2"


# Connect to MLflow

client = MlflowClient(
    tracking_uri=MLFLOW_TRACKING_URI
)


# Promote model to production

client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=MODEL_VERSION,
)

print("\nModel promoted successfully!")

print(f"Model: {MODEL_NAME}")
print(f"Version: {MODEL_VERSION}")
print("Alias: champion")
