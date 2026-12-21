import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from schemas import CustomerFeatures, PredictionResponse


# =====================================================
# 1. MLflow configuration
# =====================================================

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"
)

MODEL_NAME = os.getenv(
    "MLFLOW_MODEL_NAME",
    "DataProphet_RandomForest"
)

MODEL_ALIAS = os.getenv(
    "MLFLOW_MODEL_ALIAS",
    "champion"
)


# =====================================================
# 2. Load model from MLflow Registry
# =====================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

    print(f"Loading model from MLflow: {model_uri}")

    try:
        app.state.model = mlflow.sklearn.load_model(model_uri)

        print("Machine Learning model loaded successfully!")

    except Exception as error:
        raise RuntimeError(
            f"Unable to load model from MLflow Registry: {error}"
        ) from error

    yield

    # Application shutdown
    app.state.model = None


# =====================================================
# 3. Initialize FastAPI
# =====================================================

app = FastAPI(
    title="DataProphet API",
    description="API for predicting tree planting years using a RandomForestRegressor registered in MLflow.",
    version="2.0.0",
    lifespan=lifespan,
)


# =====================================================
# 4. Health check endpoint
# =====================================================

@app.get("/health")
def health_check():

    return {
        "status": "ok",
        "model": MODEL_NAME,
        "alias": MODEL_ALIAS,
    }


# =====================================================
# 5. Prediction endpoint
# =====================================================

@app.post("/api/predict", response_model=PredictionResponse)
def predict(
    features: CustomerFeatures,
    request: Request,
):

    try:

        # Retrieve loaded model
        model = request.app.state.model

        # Convert input data into DataFrame
        input_data = pd.DataFrame([features.model_dump()])

        # Convert missing categorical values to numpy.nan
        categorical_columns = [
            "genre_bota",
            "espece",
            "stadededeveloppement",
            "hauteurarbre",
            "typenature",
        ]

        for column in categorical_columns:

            input_data[column] = input_data[column].where(
                input_data[column].notna(),
                np.nan
            )

        # Generate prediction
        prediction = float(model.predict(input_data)[0])

        # Build response
        return PredictionResponse(
            prediction=prediction,
            label=f"Année de plantation estimée : {round(prediction)}",
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(error)}",
        ) from error
