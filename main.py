import os
import json
import uuid

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from prometheus_client import make_asgi_app

from schemas import (
    CustomerFeatures,
    PredictionResponse,
    HelpData,
    HelpDataResponse,
)

from metrics import (
    PREDICTIONS_TOTAL,
    PREDICTION_DURATION,
    PREDICTION_ERRORS_TOTAL,
    classify_prediction,
)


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
# 2. Feedback storage configuration
# =====================================================

FEEDBACK_DIR = Path(
    os.getenv(
        "FEEDBACK_DIR",
        "/app/data/feedback"
    )
)


# =====================================================
# 3. Load model from MLflow Registry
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
# 4. Initialize FastAPI
# =====================================================

app = FastAPI(
    title="DataProphet API",
    description=(
        "API for predicting tree planting years using "
        "a RandomForestRegressor registered in MLflow, "
        "with Prometheus monitoring and user feedback collection."
    ),
    version="3.0.0",
    lifespan=lifespan,
)


# =====================================================
# 5. Prometheus metrics endpoint
# =====================================================
## Permite que Prometheus consulte las métricas de nuestra API.
metrics_app = make_asgi_app()

app.mount(
    "/metrics",
    metrics_app
)


# =====================================================
# 6. Health check endpoint
# =====================================================

@app.get("/health")
def health_check():

    return {
        "status": "ok",
        "model": MODEL_NAME,
        "alias": MODEL_ALIAS,
    }


# =====================================================
# 7. Prediction endpoint
# =====================================================

@app.post(
    "/api/predict",
    response_model=PredictionResponse
)
def predict(
    features: CustomerFeatures,
    request: Request,
):

    try:

        # Retrieve loaded model
        model = request.app.state.model

        # Convert input data into DataFrame
        input_data = pd.DataFrame([
            features.model_dump()
        ])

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

## registra automáticamente su duración Cada predicción.
        # Measure prediction duration
        with PREDICTION_DURATION.time():

            prediction = float(
                model.predict(input_data)[0]
            )

        # Classify prediction
        prediction_period = classify_prediction(
            prediction
        )


        # Update Prometheus counter
## Cada predicción incrementa el contador de su categoría.
        PREDICTIONS_TOTAL.labels(
            prediction_period=prediction_period
        ).inc()

        # Build response
        return PredictionResponse(
            prediction=prediction,
            label=(
                f"Année de plantation estimée : "
                f"{round(prediction)}"
            ),
        )

    except Exception as error:

        PREDICTION_ERRORS_TOTAL.inc()

        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(error)}",
        ) from error


# =====================================================
# 8. User feedback endpoint
# =====================================================
## La API recibe los datos, genera un identificador único y guarda un JSON.
@app.post(
    "/api/helpdata",
    response_model=HelpDataResponse
)
def collect_feedback(
    feedback: HelpData,
):

    try:

        # Create feedback directory if necessary
        FEEDBACK_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        # Generate unique feedback ID
        feedback_id = f"feedback_{uuid.uuid4().hex}"

        # Build feedback document
        feedback_document = {
            "feedback_id": feedback_id,
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            **feedback.model_dump(mode="json"),
        }

        # Define JSON file path
        file_path = FEEDBACK_DIR / f"{feedback_id}.json"

        # Save feedback as JSON
        with file_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                feedback_document,
                file,
                ensure_ascii=False,
                indent=4
            )

        return HelpDataResponse(
            status="success",
            message="Feedback saved successfully",
            feedback_id=feedback_id,
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Unable to save feedback: {str(error)}",
        ) from error
