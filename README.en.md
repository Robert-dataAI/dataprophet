DataProphet — Machine Learning API

Version: 2.0.0
Project: Tree Planting Year Prediction
Architecture: FastAPI + Scikit-learn + MLflow + Docker

1. Project Overview

DataProphet is a Machine Learning REST API developed with FastAPI.

The application uses a Scikit-learn RandomForestRegressor pipeline to estimate the planting year of a tree (anneedeplantation) based on its botanical characteristics and geographical coordinates.

The project has evolved from a locally stored .joblib model to an MLflow-based model management architecture.

MLflow provides experiment tracking, model versioning and model lifecycle management through the Model Registry.

The FastAPI application automatically loads the model associated with the champion alias when it starts.

2. Machine Learning Pipeline

The model uses a preprocessing and regression pipeline containing:

Missing value imputation.
One-Hot Encoding for categorical features.
Numerical preprocessing.
RandomForestRegressor.
Input features
Feature	Type
genre_bota	Categorical
espece	Categorical
stadededeveloppement	Categorical
hauteurarbre	Categorical
typenature	Categorical
latitude	Numerical
longitude	Numerical

Target variable: anneedeplantation

Dataset: data/data.pkl
Dataset size: 31,670 observations and 8 columns.

3. Technologies
Python 3.13
FastAPI
Pydantic
Scikit-learn
RandomForestRegressor
Pandas
NumPy
MLflow 3.18.0
Docker
Docker Compose
Uvicorn
Pytest
HTTPX
4. Project Structure
text
dataprophet/
│
├── main.py
├── schemas.py
│
├── train.py
├── retrain.py
├── register_model.py
├── promote_model.py
│
├── Dockerfile
├── docker-compose.yml
│
├── requirements.txt
├── requirements-lock.txt
│
├── data/
│   └── data.pkl
│
├── tests/
│
├── ML1_GridSearch_RandomForest.ipynb
│
├── README.md
├── README.en.md
└── README.fr.md

5. Installation and Environment Setup
Prerequisites
Ubuntu/Linux or another Docker-compatible operating system.
Python 3.13.
Docker.
Docker Compose.
Create and activate the virtual environment

From the project directory:

bash
python3.13 -m venv .venv
source .venv/bin/activate


Install the dependencies:

bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt


Check the MLflow installation:

bash
python -c "import mlflow; print(mlflow.__version__)"


Expected version:

text
3.18.0

6. Start the Docker Environment

The project uses Docker Compose to manage two services:

MLflow: experiment tracking and model registry.
API: FastAPI prediction service.

Start the services:

bash
docker compose up -d --build


Check their status:

bash
docker compose ps


View MLflow logs:

bash
docker compose logs -f mlflow


View API logs:

bash
docker compose logs -f api

Available services
Service	Address
MLflow UI	http://localhost:5000
FastAPI	http://localhost:8000
Swagger UI	http://localhost:8000/docs
Health check	http://localhost:8000/health

The MLflow backend uses SQLite, with persistent data stored in the Docker volume mlflow_data.

The API connects to MLflow through the internal Docker network using:

text
http://mlflow:5000

7. MLflow Experiment Tracking

The training script train.py instruments the Scikit-learn pipeline with MLflow.

The experiment name is:

text
DataProphet_Training


Two training runs are executed with different RandomForest configurations.

Run 1
text
n_estimators = 100
max_depth = 10
random_state = 42

Run 2
text
n_estimators = 200
max_depth = 15
random_state = 42


The following metrics are recorded:

MAE (Mean Absolute Error).
RMSE (Root Mean Squared Error).
R² (Coefficient of Determination).
Training results
Metric	Run 1	Run 2
MAE	6.4519	4.4095
RMSE	9.2425	7.4198
R²	0.7362	0.8300

Run 2 achieved better results and was selected as the initial registered model.

Execute training

With Docker Compose running:

bash
MLFLOW_TRACKING_URI=http://localhost:5000 python train.py


The experiment results are available in the MLflow UI.

8. Model Registry

The registered model is named:

text
DataProphet_RandomForest


The Model Registry manages model versions and aliases.

Initial model lifecycle:

Version	Description
Version 1	Initial registered model
Version 2	Retrained model
Register the initial model
bash
MLFLOW_TRACKING_URI=http://localhost:5000 python register_model.py


The initial model is registered and assigned the staging alias.

Model aliases

The project uses two aliases:

staging: identifies a candidate model undergoing evaluation.
champion: identifies the model currently selected for API serving.

In this project, champion represents the production model.

MLflow 3 uses model aliases rather than the older fixed model stages such as Staging and Production.

9. Model Retraining

The retrain.py script retrains the RandomForestRegressor using the available dataset.

It performs the following operations:

Retrieves the current registered model.
Loads the training dataset.
Trains a new model.
Evaluates its performance.
Compares the new model against the current registered version.
Registers a new model version when the acceptance criteria are met.
Assigns the staging alias to the new version.

Execute:

bash
MLFLOW_TRACKING_URI=http://localhost:5000 python retrain.py


Example execution results:

text
Current registered model:
Version: 1
MAE: 4.4095
R2: 0.8300

Retraining completed!

New model registered successfully!
Model: DataProphet_RandomForest
Version: 2
Alias: staging


The acceptance criteria are defined in the retraining script.

10. Promote a Model

The script promote_model.py manages the promotion of a registered model.

Execute:

bash
MLFLOW_TRACKING_URI=http://localhost:5000 python promote_model.py


Example result:

text
Model promoted successfully!
Model: DataProphet_RandomForest
Version: 2
Alias: champion


The champion alias identifies the version selected for production serving.

11. FastAPI Integration with MLflow

The API no longer loads a local model.joblib file.

Instead, main.py retrieves the model from the MLflow Model Registry using its alias.

Configuration:

python
MODEL_NAME = "DataProphet_RandomForest"
MODEL_ALIAS = "champion"


Model loading:

python
model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

app.state.model = mlflow.sklearn.load_model(model_uri)


The model is loaded once during application startup through FastAPI's lifespan mechanism.

This architecture allows model versions to change without modifying the API source code.

After promoting another version, restart the API service to load the updated alias:

bash
docker compose restart api

12. API Documentation

Swagger UI:

http://localhost:8000/docs

Available endpoints
Method	Endpoint	Description
GET	/health	Check API availability
POST	/api/predict	Predict the tree planting year
Health check

Request:

bash
curl http://localhost:8000/health


Expected response:

json
{
  "status": "ok",
  "model": "DataProphet_RandomForest",
  "alias": "champion"
}

Prediction request
bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "genre_bota": "Prunus",
    "espece": "serrulata",
    "stadededeveloppement": "Arbre jeune",
    "hauteurarbre": null,
    "typenature": null,
    "latitude": 45.167098,
    "longitude": 5.740132
  }'


Example response:

json
{
  "prediction": 2013.6113365451515,
  "label": "Année de plantation estimée : 2014"
}


The prediction is a statistical estimate, not a confirmed planting date.

13. Input Validation

The API uses Pydantic to validate incoming requests.

Validation rules:

All seven input fields are required.
Null values are accepted.
Empty categorical strings are rejected.
Latitude must be between -90 and 90.
Longitude must be between -180 and 180.
Unexpected fields are rejected.
Unknown categorical values are handled by the model pipeline.

Invalid requests return HTTP 422.

14. Automated Tests

The project uses Pytest and HTTPX.

Execute:

bash
python -m pytest -v


Tests should be run with the dependencies installed and with any required model or application fixtures configured.

15. Useful Docker Commands

Start the environment:

bash
docker compose up -d


Rebuild the API:

bash
docker compose up -d --build api


Check running containers:

bash
docker compose ps


View API logs:

bash
docker compose logs -f api


Stop the environment:

bash
docker compose down


Stop the environment without deleting persistent MLflow data:

bash
docker compose down


The named volume mlflow_data is preserved by this command.

Warning: docker compose down -v also removes the MLflow volume and its stored experiments, runs and registry data. Do not use it unless you intentionally want to reset the MLflow environment.

16. Dependencies and Reproducibility

Project dependencies are declared in:

text
requirements.txt


The installed package versions can be recorded in:

text
requirements-lock.txt


To regenerate the lock file from the active virtual environment:

bash
python -m pip freeze > requirements-lock.txt


Keep the Scikit-learn version consistent between training and model serving to avoid model compatibility problems.

17. Project Architecture
text
                   DATASET
                      |
                      v
                   train.py
                      |
                MLflow Tracking
                      |
                Experiment Runs
                      |
                      v
                Model Registry
                      |
               DataProphet_RandomForest
                      |
                +-----+-----+
                |           |
             staging     champion
                |           |
                |           v
                |         FastAPI
                |           |
                |           v
                |       Predictions
                |
             retrain.py
                |
           New model version

18. Project Objective

The main objective of DataProphet is to demonstrate the complete lifecycle of a Machine Learning model:

Experiment tracking with MLflow.
Training and comparison of Scikit-learn models.
Model registration and versioning.
Model evaluation and retraining.
Model promotion through aliases.
Integration of MLflow Model Registry with FastAPI.
Containerized deployment using Docker Compose.

The model is no longer managed as an isolated .joblib file. It is tracked, versioned and managed through a centralized Model Registry.

DataProphet — From Machine Learning experimentation to model deployment.

19. API Monitoring with Prometheus

DataProphet integrates Prometheus to monitor API activity and collect application performance metrics.

The FastAPI application exposes a dedicated monitoring endpoint:

text
http://localhost:8000/metrics

Available metrics

The application currently exposes the following custom metrics:

Metric	Type	Description
dataprophet_predictions_total	Counter	Total number of predictions generated
dataprophet_prediction_duration_seconds	Histogram	Time spent generating predictions
dataprophet_prediction_errors_total	Counter	Total number of prediction errors

Predictions are also classified into four planting-year periods:

before_2000
2000_2010
2010_2020
after_2020
Prometheus configuration

Prometheus uses the following configuration:

yaml
global:
  scrape_interval: 5s
  evaluation_interval: 5s

scrape_configs:
  - job_name: "dataprophet-api"
    metrics_path: "/metrics"
    static_configs:
      - targets: ["api:8000"]


Prometheus collects metrics from the API through the internal Docker network.

Accessing Prometheus

Prometheus Web UI:

text
http://localhost:9090


The API target should appear as:

text
dataprophet-api


A healthy target displays the status:

text
UP

Example PromQL queries

Total predictions:

promql
dataprophet_predictions_total


Predictions per minute:

promql
sum(rate(dataprophet_predictions_total[5m])) * 60


Average prediction duration:

promql
rate(dataprophet_prediction_duration_seconds_sum[5m])
/
rate(dataprophet_prediction_duration_seconds_count[5m])


Total prediction errors:

promql
dataprophet_prediction_errors_total

20. Monitoring Visualization with Grafana

DataProphet integrates Grafana to visualize application metrics collected by Prometheus.

Grafana provides dashboards for monitoring API activity and model prediction performance.

Grafana configuration

Grafana is configured through Docker Compose with persistent storage and provisioning files.

The project includes:

text
grafana/
├── dashboards/
│   └── dataprophet-monitoring.json
└── provisioning/
    ├── dashboards/
    │   └── dashboard.yml
    └── datasources/
        └── prometheus.yml


Prometheus is configured as the Grafana data source.

Accessing Grafana

Grafana Web UI:

text
http://localhost:3000

Dashboard

The DataProphet Monitoring dashboard provides a visual overview of:

Total predictions generated.
Prediction activity over time.
Prediction distribution by planting-year period.
Prediction execution duration.
Prediction errors.

The dashboard uses PromQL queries to retrieve metrics from Prometheus.

This monitoring architecture provides visibility into API behavior and prediction activity.

21. User Feedback Collection

DataProphet includes a feedback collection mechanism that allows users to submit the predicted planting year together with the actual value, when available.

The feedback endpoint is:

text
POST /api/helpdata

Input schema

The API validates incoming feedback using Pydantic.

Field	Type	Description
predicted_value	float	Predicted planting year
actual_value	float or null	Actual planting year provided by the user
comment	string or null	Optional user comment

Validation rules:

predicted_value must be greater than zero.
actual_value must be greater than zero when provided.
Empty comments are converted to null.
Unexpected fields are rejected.
Feedback storage

Each submission generates a unique identifier.

Feedback records are stored as individual JSON files in:

text
data/feedback/


Each JSON document contains:

Unique feedback ID.
UTC timestamp.
Predicted value.
Actual value.
User comment.

Example:

json
{
    "feedback_id": "feedback_example",
    "timestamp": "2026-12-22T16:41:37.578637+00:00",
    "predicted_value": 1998.5,
    "actual_value": 1999.0,
    "comment": "Prediction was very accurate."
}


The feedback directory is mounted as a Docker bind volume, allowing the files to persist on the host machine.

This mechanism provides a foundation for future prediction quality analysis and model improvement.

22. Automated Testing and Validation

DataProphet uses Pytest and FastAPI TestClient to validate API functionality.

The automated test suite covers the following areas:

Test	Description
Health endpoint	Checks API availability
Valid prediction	Verifies successful predictions
Missing required field	Checks input validation
Invalid latitude	Rejects invalid geographical coordinates
Unknown category	Verifies handling of unknown categorical values
Metrics endpoint	Checks Prometheus metrics availability
Feedback endpoint	Validates feedback submission
Running the tests

Activate the virtual environment:

bash
source .venv/bin/activate


Execute the complete test suite:

bash
python -m pytest tests/ -v

Latest validation results
text
7 passed, 1 warning


All seven automated tests passed successfully.

The warning concerns a deprecated AnyIO compatibility alias in the installed Starlette dependency. It does not prevent the tests from passing.

Automated testing helps ensure that the API endpoints, input validation, monitoring integration and feedback collection behave as expected.