import os

import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow import MlflowClient

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# =====================================================
# 1. MLflow configuration
# =====================================================

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"
)

EXPERIMENT_NAME = "DataProphet_Training"
MODEL_NAME = "DataProphet_RandomForest"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

client = MlflowClient()


# =====================================================
# 2. Get current staging model
# =====================================================

current_version = client.get_model_version_by_alias(
    MODEL_NAME,
    "staging"
)

current_run = client.get_run(current_version.run_id)

current_mae = current_run.data.metrics["MAE"]
current_r2 = current_run.data.metrics["R2"]

print("Current registered model:")
print(f"Version: {current_version.version}")
print(f"MAE: {current_mae:.4f}")
print(f"R2: {current_r2:.4f}")


# =====================================================
# 3. Load dataset
# =====================================================

DATA_PATH = "data/data.pkl"

df = pd.read_pickle(DATA_PATH)

print("\nDataset loaded successfully")
print(f"Dataset shape: {df.shape}")


# =====================================================
# 4. Define features and target
# =====================================================

TARGET = "anneedeplantation"

df = df.dropna(subset=[TARGET])

X = df.drop(columns=[TARGET])
y = df[TARGET]

categorical_features = [
    "genre_bota",
    "espece",
    "stadededeveloppement",
    "hauteurarbre",
    "typenature",
]

numerical_features = [
    "latitude",
    "longitude",
]


# =====================================================
# 5. Train / Test split
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)


# =====================================================
# 6. Preprocessing
# =====================================================

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="missing"
        )),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
)

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", categorical_pipeline, categorical_features),
        ("numerical", numerical_pipeline, numerical_features),
    ]
)


# =====================================================
# 7. Train new model
# =====================================================

params = {
    "n_estimators": 200,
    "max_depth": 15,
    "random_state": 42,
}

with mlflow.start_run(run_name="RandomForest_Retrain"):

    print("\nStarting retraining...")

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    **params,
                    n_jobs=-1
                ),
            ),
        ]
    )

    model_pipeline.fit(X_train, y_train)

    predictions = model_pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = mean_squared_error(
        y_test,
        predictions
    ) ** 0.5

    r2 = r2_score(y_test, predictions)

    # Log parameters
    mlflow.log_params(params)

    # Log metrics
    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("RMSE", rmse)
    mlflow.log_metric("R2", r2)

    # Log model
    model_info = mlflow.sklearn.log_model(
        sk_model=model_pipeline,
        name="random_forest_model",
        input_example=X_train.head(5),
        skops_trusted_types=[
            "numpy.dtype",
            "sklearn.tree._tree.Tree",
        ],
    )

    run_id = mlflow.active_run().info.run_id

    print("\nRetraining completed!")

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")


# =====================================================
# 8. Compare with current model
# =====================================================

print("\nModel comparison:")

print(f"Current MAE: {current_mae:.4f}")
print(f"New MAE:     {mae:.4f}")

print(f"Current R2:  {current_r2:.4f}")
print(f"New R2:      {r2:.4f}")


# =====================================================
# 9. Register new version if performance improves
# =====================================================

if mae <= current_mae and r2 >= current_r2:

    print("\nNew model meets acceptance criteria.")

    registered_model = mlflow.register_model(
        model_uri=model_info.model_uri,
        name=MODEL_NAME,
    )

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="staging",
        version=registered_model.version,
    )

    print("\nNew model registered successfully!")

    print(f"Model: {MODEL_NAME}")
    print(f"Version: {registered_model.version}")
    print("Alias: staging")

else:

    print("\nNew model does not improve the current model.")

    print("Model was NOT registered.")

print("\nRetraining process completed!")
