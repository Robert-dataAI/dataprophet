from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Request
from schemas import CustomerFeatures, PredictionResponse


# Model path
MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"


# Load model at application startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")
    ## Lo modificamos para que trabaje DIRECTAMENTE con la mejor version registrada en MLflow
    app.state.model = joblib.load(MODEL_PATH)
    
    ## Nueva version:
    # model_uri = "models:/DataProphet_RandomForest@champion"

    # app.state.model = mlflow.sklearn.load_model(model_uri)
    


    print("Machine Learning model loaded successfully")

    yield

    # Application shutdown
    app.state.model = None


# Initialize FastAPI
app = FastAPI(
    title="DataProphet API",
    description="API for predicting tree planting years using a RandomForestRegressor.",
    version="1.0.0",
    lifespan=lifespan,
)


# Health check endpoint
@app.get("/health")
def health_check():
    return {"status": "ok"}


# Prediction endpoint
@app.post("/api/predict", response_model=PredictionResponse)
def predict(
    features: CustomerFeatures,
    request: Request,
):
    try:
        # Retrieve the loaded model
        model = request.app.state.model

        # Convert input data into a DataFrame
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
                input_data[column].notna(), np.nan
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
