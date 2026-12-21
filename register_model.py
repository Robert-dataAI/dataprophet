import mlflow
from mlflow import MlflowClient


# MLflow configuration
MLFLOW_TRACKING_URI = "http://localhost:5000"

EXPERIMENT_NAME = "DataProphet_Training"

MODEL_NAME = "DataProphet_RandomForest"

BEST_RUN_ID = "937496afd31042ea96966405d6a47cfb"


# Connect to MLflow
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

client = MlflowClient()


# Register the best model
model_uri = f"runs:/{BEST_RUN_ID}/random_forest_model"

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=MODEL_NAME,
)

print("\nModel registered successfully!")

print(f"Model name: {registered_model.name}")
print(f"Model version: {registered_model.version}")


# Set initial alias
client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="staging",
    version=registered_model.version,
)

print("\nModel promoted to STAGING")
