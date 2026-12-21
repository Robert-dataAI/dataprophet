# DataProphet — Corrigé de l’itération 1

## 1. Périmètre et adaptation du sujet

Le kit apprenant décrit un RandomForestClassifier de churn. Le notebook fourni, `ML1_GridSearch_RandomForest.ipynb`, entraîne en réalité un RandomForestRegressor pour prédire `anneedeplantation`. Ce corrigé utilise ce dernier, sans inventer de modèle de churn. Les noms des classes `CustomerFeatures` et `PredictionResponse` et les routes du kit sont conservés.

Le pipeline exporté est celui de la section 7 du notebook, avant la sélection de features de la section 10. Il inclut l’imputation, la standardisation, le one-hot encoding et la forêt. Le fichier `model.joblib` est un nouvel export issu d’un réentraînement, et non un renommage du pickle fourni. Le script reprend les meilleurs paramètres enregistrés dans les sorties du notebook (100 arbres, profondeur 15), avec le même découpage et la même graine. La recherche complète n’a pas été relancée pour produire cet export ; elle reste disponible via `--grid-search`.

## 2. Installation et lancement (missions 1.2 et 1.3)

Depuis le répertoire `dataprophet`, choisir une seule des deux méthodes ci-dessous. Utiliser Python 3.13 (le modèle a été entraîné avec Python 3.13.5). Les deux méthodes installent les mêmes dépendances depuis `requirements.txt`, sans Conda.

### Option A — uv

Avec `uv` déjà installé :

```sh
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Option B — pip

Avec Python 3.13, `venv` et pip déjà installés :

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Sous Windows (PowerShell), remplacer `source .venv/bin/activate` par `.venv\Scripts\Activate.ps1` et, pour la méthode pip, utiliser `py -3.13 -m venv .venv`.

### Lancement du service (les deux méthodes)

```sh
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Ouvrir http://127.0.0.1:8000/docs pour Swagger UI.

```sh
curl http://127.0.0.1:8000/health
# {"status":"ok"}
```

Pour créer le dépôt Git demandé :

```sh
git init
git add .
git commit -m "Iteration 1: expose ML1 model with FastAPI"
```

## 3. Contrat des données (mission 1.4)

| Champ | Type | Exemple |
|---|---|---|
| genre_bota | chaîne | Tilia |
| espece | chaîne | henryana |
| stadededeveloppement | chaîne | Arbre jeune |
| hauteurarbre | chaîne | Moins de 10 m |
| typenature | chaîne | Libre |
| latitude | nombre [-90, 90] | 45.167347 |
| longitude | nombre [-180, 180] | 5.740972 |

Tous les champs doivent être présents ; `null` est accepté car le pipeline contient des imputers. Une chaîne vide, un champ inattendu ou une coordonnée invalide est rejeté (HTTP 422). Les catégories inconnues restent acceptées, conformément à `OneHotEncoder(handle_unknown='ignore')`. La cible `anneedeplantation` ne doit pas être envoyée.

## 4. Prédiction réelle (mission 1.5)

```sh
curl -X POST http://127.0.0.1:8000/api/predict \
  -H 'Content-Type: application/json' \
  --data-binary @example.json
```

Résultat obtenu avec le modèle livré :

```json
{"prediction":1993.0122295037654,"label":"Année de plantation estimée : 1993"}
```

La valeur réelle du spécimen de l'exemple est 1975 : il s'agit d'une estimation statistique, pas d'une date certaine. Le label arrondit la prédiction pour la lecture, tandis que `prediction` conserve la valeur brute.

Le lifespan charge le pipeline une fois au démarrage par processus serveur. Contrairement à la consigne générique du kit, il faut ici fournir un DataFrame 2D avec les noms de colonnes : le `ColumnTransformer` du notebook sélectionne les colonnes par nom. Un tableau NumPy seul perdrait cette information. Les valeurs JSON null sont converties en NaN pour l’imputation sklearn.

## 5. Réentraînement et vérification

```sh
python train_model.py
# Facultatif : reproduire également la recherche des hyperparamètres
python train_model.py --grid-search
python -m pytest -q
```

Le notebook original et les données d’entraînement sont inclus pour la reproductibilité. Le script autonome évite d'installer les bibliothèques de visualisation du notebook. Pour exécuter le notebook lui-même, installer en plus Jupyter, matplotlib et seaborn avec `uv pip install jupyter matplotlib seaborn` ou `python -m pip install jupyter matplotlib seaborn`. Redémarrer le serveur après un nouvel export.

Résultats du réentraînement : MAE 6,49 ans ; RMSE 9,81 ans ; R² 0,702. Voir `training.log` et `test-results.txt`. Les tests couvrent les routes, Swagger, la concordance avec sklearn, les champs manquants, les valeurs invalides, null et les catégories inconnues.

Charger exclusivement des fichiers pickle/joblib de confiance : leur désérialisation peut exécuter du code. Ce corrigé est un service local pédagogique ; Docker, authentification et déploiement de production ne font pas partie de cette itération.

Les versions des dépendances directes dans `requirements.txt` correspondent à celles de l'environnement Python 3.13.5 utilisé pour les tests. Les dépendances transitives ne sont pas intégralement verrouillées. Conserver notamment la version de scikit-learn pour la compatibilité du modèle sérialisé. Une installation dans un environnement neuf nécessite l'accès aux paquets PyPI (ou à un miroir).




### ----------------------------------------------------------------------------------------
##   Déploiement de modèles ML "DataProphet" - Itération 3 VS 1.0                          -
### ----------------------------------------------------------------------------------------


### DataProphet — Machine Learning API
# 1. Description

DataProphet is a REST API developed with FastAPI that exposes a pre-trained Scikit-learn machine learning model.

The model uses a RandomForestRegressor pipeline to predict the planting year of a tree (anneedeplantation) based on 
its botanical characteristics and geographical coordinates.

The pipeline includes:

```python
  -- Missing value imputation.
  -- Feature standardization.
  -- One-Hot Encoding.
  -- RandomForestRegressor.
```

The model is serialized in model.joblib and loaded automatically when the API starts.

# 2. Technologies

  Python 3.13.5
  uv
  FastAPI
  Pydantic
  Scikit-learn
  Pandas
  NumPy
  Joblib
  Uvicorn
  Pytest
  HTTPX


# 3. Project structure

  dataprophet/
  │
  ├── main.py
  ├── schemas.py
  ├── model.joblib
  ├── requirements.txt
  ├── requirements-lock.txt
  ├── README.md
  └── ML1_GridSearch_RandomForest.ipynb

# 4. Installation
  Prerequisites
  Ubuntu/Linux
  Python 3.13.5
  uv

# Install uv if necessary:
  bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source $HOME/.local/bin/env


# Create the virtual environment

From the project directory:

  bash
  uv venv --python 3.13.5 .venv


# Activate it:

  bash
  source .venv/bin/activate

Install dependencies
  bash
  uv pip install -r requirements.txt


# 5. Run the API

Start the FastAPI server:

bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000


The API will be available at:

http://127.0.0.1:8000


# 6. API documentation

FastAPI automatically generates interactive documentation using Swagger UI.

Open:

http://127.0.0.1:8000/docs

Available endpoints:

# Method	    Endpoint	        Description
  GET	        /health	          Check API availability
  POST	      /api/predict	    Predict the tree planting year


# 7. Health check

Request:

bash
curl http://127.0.0.1:8000/health


Expected response:

json
{
  "status": "ok"
}


# 8. Make a prediction

Endpoint:

POST /api/predict

Example request:

bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "genre_bota": "Tilia",
    "espece": "henryana",
    "stadededeveloppement": "Arbre jeune",
    "hauteurarbre": "Moins de 10 m",
    "typenature": "Libre",
    "latitude": 45.167347,
    "longitude": 5.740972
  }'


Expected response:

json
{
  "prediction": 1993.0122295037654,
  "label": "Année de plantation estimée : 1993"
}


The prediction represents a statistical estimate, not a confirmed planting date.


# 9. Input validation

The API validates incoming data using Pydantic.

The following rules apply:

All seven input fields are required.
Null values are accepted.
Empty categorical strings are rejected.
Latitude must be between -90 and 90.
Longitude must be between -180 and 180.
Unexpected fields are rejected.
Unknown categories are accepted by the model pipeline.

Invalid requests return HTTP 422.


## 10. Automated tests

The API includes automated tests using Pytest and HTTPX.

The tests cover:

- Health endpoint availability.
- Successful model predictions.
- Missing required fields.
- Invalid geographical coordinates.
- Unknown categorical values.

Run the tests:

```bash
python -m pytest -v
```



# 11. Dependencies

The main dependencies are declared in requirements.txt.

The file requirements-lock.txt records the installed package versions for environment reproducibility.

To regenerate it:

bash
uv pip freeze > requirements-lock.txt


# 12. Git repository

Initialize the repository:

bash
git init
git add .
git commit -m "Iteration 1: expose ML1 model with FastAPI"
git status
git add .
git commit -m "Add automated API tests with Pytest"
git status

