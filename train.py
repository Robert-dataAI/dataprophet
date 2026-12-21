import os

import mlflow
import mlflow.sklearn
import pandas as pd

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

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)


# =====================================================
# 2. Load dataset
# =====================================================

DATA_PATH = "data/data.pkl"

df = pd.read_pickle(DATA_PATH)

print("Dataset loaded successfully")
print(f"Dataset shape: {df.shape}")


# =====================================================
# 3. Define features and target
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
# 4. Train / Test split
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)


# =====================================================
# 5. Preprocessing
# =====================================================

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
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
# 6. Training configurations
# =====================================================

configurations = [
    {
        "n_estimators": 100,
        "max_depth": 10,
        "random_state": 42,
    },
    {
        "n_estimators": 200,
        "max_depth": 15,
        "random_state": 42,
    },
]


# =====================================================
# 7. Execute experiments
# =====================================================

results = []

for index, params in enumerate(configurations, start=1):
## mlflow.start_run()  --> Ouvre une session de log
    with mlflow.start_run(run_name=f"RandomForest_Run_{index}"):

        print(f"\nStarting Run {index}")

        model_pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "regressor",
                    RandomForestRegressor(**params, n_jobs=-1),
                ),
            ]
        )

        model_pipeline.fit(X_train, y_train)

        predictions = model_pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        r2 = r2_score(y_test, predictions)

        # Log parameters
        mlflow.log_params(params)

        # Log metrics
        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("RMSE", rmse)
        mlflow.log_metric("R2", r2)

        # Log model
        mlflow.sklearn.log_model(
        sk_model=model_pipeline,
        name="random_forest_model",
        input_example=X_train.head(5),
        skops_trusted_types=[                   ## Permite indicarle al modelo que confie en los siguientes tipos: 
            "numpy.dtype",                          
            "sklearn.tree._tree.Tree",
        ],
)

        
        ## antigua vercion: genera error al intentar guardar el modelo como Artifact
        # mlflow.sklearn.log_model(
        #     sk_model=model_pipeline,
        #     name="random_forest_model",
        #     input_example=X_train.head(5),
        # )

        results.append(
            {
                "run_id": mlflow.active_run().info.run_id,
                "run_number": index,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
            }
        )

        print(f"Run {index} completed")
        print(f"MAE: {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R2: {r2:.4f}")


# =====================================================
# 8. Compare results
# =====================================================

results_df = pd.DataFrame(results)

print("\nExperiment comparison:")
print(results_df)

best_run = results_df.loc[results_df["MAE"].idxmin()]

print("\nBest model:")
print(best_run)

print("\nTraining completed successfully!")
