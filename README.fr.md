DataProphet — API de Machine Learning

Version : 2.0.0
Projet : Prédiction de l'année de plantation des arbres
Architecture : FastAPI + Scikit-learn + MLflow + Docker

1. Présentation du projet

DataProphet est une API REST de Machine Learning développée avec FastAPI.

L'application utilise un pipeline Scikit-learn basé sur RandomForestRegressor pour estimer l'année de plantation d'un arbre (anneedeplantation) à partir de ses caractéristiques botaniques et de ses coordonnées géographiques.

Le projet a évolué d'un modèle stocké localement au format .joblib vers une architecture de gestion des modèles basée sur MLflow.

MLflow permet de suivre les expériences, de comparer les entraînements, de versionner les modèles et de gérer leur cycle de vie à travers le Model Registry.

Au démarrage, l'API FastAPI charge automatiquement le modèle associé à l'alias champion.

2. Pipeline de Machine Learning

Le modèle utilise un pipeline de prétraitement et de régression comprenant :

Imputation des valeurs manquantes.
One-Hot Encoding des variables catégorielles.
Prétraitement des variables numériques.
RandomForestRegressor.
Variables d'entrée
Variable	Type
genre_bota	Catégorielle
espece	Catégorielle
stadededeveloppement	Catégorielle
hauteurarbre	Catégorielle
typenature	Catégorielle
latitude	Numérique
longitude	Numérique

Variable cible : anneedeplantation

Dataset : data/data.pkl
Taille du dataset : 31 670 observations et 8 colonnes.

3. Technologies utilisées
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
4. Structure du projet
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

5. Installation et configuration de l'environnement
Prérequis
Ubuntu/Linux ou un système compatible avec Docker.
Python 3.13.
Docker.
Docker Compose.
Création et activation de l'environnement virtuel

Depuis le répertoire du projet :

bash
python3.13 -m venv .venv
source .venv/bin/activate


Installation des dépendances :

bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt


Vérification de l'installation de MLflow :

bash
python -c "import mlflow; print(mlflow.__version__)"


Version attendue :

text
3.18.0

6. Démarrage de l'environnement Docker

Le projet utilise Docker Compose pour gérer deux services :

MLflow : suivi des expériences et registre des modèles.
API : service de prédiction FastAPI.

Démarrer les services :

bash
docker compose up -d --build


Vérifier leur état :

bash
docker compose ps


Consulter les logs de MLflow :

bash
docker compose logs -f mlflow


Consulter les logs de l'API :

bash
docker compose logs -f api

Services disponibles
Service	Adresse
Interface MLflow	http://localhost:5000
FastAPI	http://localhost:8000
Swagger UI	http://localhost:8000/docs
Vérification de santé	http://localhost:8000/health

Le backend MLflow utilise SQLite. Les données persistantes sont conservées dans le volume Docker mlflow_data.

L'API communique avec MLflow à travers le réseau interne Docker en utilisant :

text
http://mlflow:5000

7. Suivi des expériences avec MLflow Tracking

Le script train.py instrumente le pipeline Scikit-learn avec MLflow.

Le nom de l'expérience est :

text
DataProphet_Training


Deux exécutions d'entraînement sont réalisées avec des configurations différentes de RandomForest.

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


Les métriques suivantes sont enregistrées :

MAE (Mean Absolute Error).
RMSE (Root Mean Squared Error).
R² (Coefficient de détermination).
Résultats de l'entraînement
Métrique	Run 1	Run 2
MAE	6.4519	4.4095
RMSE	9.2425	7.4198
R²	0.7362	0.8300

Le Run 2 présente les meilleurs résultats et a été sélectionné comme modèle initial à enregistrer.

Exécution de l'entraînement

Avec Docker Compose démarré :

bash
MLFLOW_TRACKING_URI=http://localhost:5000 python train.py


Les résultats des expériences sont consultables dans l'interface MLflow.

8. Model Registry — Registre des modèles

Le modèle enregistré porte le nom :

text
DataProphet_RandomForest


Le Model Registry permet de gérer les versions et les alias des modèles.

Historique initial :

Version	Description
Version 1	Modèle initial enregistré
Version 2	Modèle réentraîné
Enregistrement du modèle initial
bash
MLFLOW_TRACKING_URI=http://localhost:5000 python register_model.py


Le modèle initial est enregistré et reçoit l'alias staging.

Gestion des alias

Le projet utilise deux alias :

staging : identifie un modèle candidat en cours d'évaluation.
champion : identifie le modèle actuellement sélectionné pour être utilisé par l'API.

Dans ce projet, l'alias champion représente le modèle de production.

MLflow 3 utilise les alias de modèles à la place des anciens stages fixes tels que Staging et Production.

9. Réentraînement du modèle

Le script retrain.py permet de réentraîner le RandomForestRegressor à partir du dataset disponible.

Il réalise les opérations suivantes :

Récupération du modèle actuellement enregistré.
Chargement du dataset d'entraînement.
Entraînement d'un nouveau modèle.
Évaluation de ses performances.
Comparaison avec la version actuellement enregistrée.
Enregistrement d'une nouvelle version lorsque les critères d'acceptation sont satisfaits.
Attribution de l'alias staging à la nouvelle version.

Exécution :

bash
MLFLOW_TRACKING_URI=http://localhost:5000 python retrain.py


Exemple de résultat :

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


Les critères d'acceptation sont définis dans le script de réentraînement.

10. Promotion d'un modèle

Le script promote_model.py permet de gérer la promotion d'un modèle enregistré.

Exécution :

bash
MLFLOW_TRACKING_URI=http://localhost:5000 python promote_model.py


Exemple de résultat :

text
Model promoted successfully!
Model: DataProphet_RandomForest
Version: 2
Alias: champion


L'alias champion identifie la version sélectionnée pour être utilisée en production.

11. Intégration de FastAPI avec MLflow

L'API ne charge plus directement un fichier local model.joblib.

Le fichier main.py récupère désormais le modèle depuis le MLflow Model Registry à partir de son alias.

Configuration :

python
MODEL_NAME = "DataProphet_RandomForest"
MODEL_ALIAS = "champion"


Chargement du modèle :

python
model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

app.state.model = mlflow.sklearn.load_model(model_uri)


Le modèle est chargé une seule fois au démarrage de l'application grâce au mécanisme lifespan de FastAPI.

Cette architecture permet de changer de version du modèle sans modifier le code source de l'API.

Après la promotion d'une autre version, redémarrer le service API pour charger le nouvel alias :

bash
docker compose restart api

12. Documentation de l'API

Interface Swagger :

http://localhost:8000/docs

Endpoints disponibles
Méthode	Endpoint	Description
GET	/health	Vérification de disponibilité de l'API
POST	/api/predict	Prédiction de l'année de plantation
Vérification de santé

Requête :

bash
curl http://localhost:8000/health


Réponse attendue :

json
{
  "status": "ok",
  "model": "DataProphet_RandomForest",
  "alias": "champion"
}

Requête de prédiction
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


Exemple de réponse :

json
{
  "prediction": 2013.6113365451515,
  "label": "Année de plantation estimée : 2014"
}


La prédiction est une estimation statistique et non une date de plantation confirmée.

13. Validation des données

L'API utilise Pydantic pour valider les requêtes entrantes.

Règles de validation :

Les sept champs d'entrée sont obligatoires.
Les valeurs null sont acceptées.
Les chaînes catégorielles vides sont rejetées.
La latitude doit être comprise entre -90 et 90.
La longitude doit être comprise entre -180 et 180.
Les champs supplémentaires sont rejetés.
Les catégories inconnues sont gérées par le pipeline du modèle.

Les requêtes invalides renvoient le code HTTP 422.

14. Tests automatisés

Le projet utilise Pytest et HTTPX.

Exécution :

bash
python -m pytest -v


Les tests doivent être exécutés avec les dépendances installées et les éventuelles fixtures du modèle ou de l'application correctement configurées.

15. Commandes Docker utiles

Démarrer l'environnement :

bash
docker compose up -d


Reconstruire l'API :

bash
docker compose up -d --build api


Vérifier les conteneurs :

bash
docker compose ps


Consulter les logs de l'API :

bash
docker compose logs -f api


Arrêter l'environnement :

bash
docker compose down


Cette commande conserve le volume nommé mlflow_data.

Attention : la commande docker compose down -v supprime également le volume MLflow et les expériences, exécutions et versions de modèles qui y sont stockées. Ne l'utiliser que si une réinitialisation complète est souhaitée.

16. Dépendances et reproductibilité

Les dépendances du projet sont déclarées dans :

text
requirements.txt


Les versions des paquets installés peuvent être enregistrées dans :

text
requirements-lock.txt


Pour régénérer ce fichier à partir de l'environnement virtuel actif :

bash
python -m pip freeze > requirements-lock.txt


Il est important de conserver une version cohérente de Scikit-learn entre l'entraînement et le service de prédiction afin d'éviter les problèmes de compatibilité des modèles sérialisés.

17. Architecture du projet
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
            Nouvelle version

18. Objectif du projet

L'objectif principal de DataProphet est de démontrer le cycle de vie complet d'un modèle de Machine Learning :

Suivi des expériences avec MLflow.
Entraînement et comparaison de modèles Scikit-learn.
Enregistrement et versionnement des modèles.
Évaluation et réentraînement.
Promotion des modèles à travers des alias.
Intégration du MLflow Model Registry avec FastAPI.
Déploiement conteneurisé avec Docker Compose.

Le modèle n'est plus géré comme un simple fichier .joblib isolé. Il est désormais suivi, versionné et administré à travers un registre centralisé de modèles.

DataProphet — De l'expérimentation Machine Learning au déploiement des modèles.

19. Surveillance de l'API avec Prometheus

DataProphet intègre Prometheus pour surveiller l'activité de l'API et collecter les métriques relatives aux performances de l'application.

L'application FastAPI expose un endpoint dédié à la surveillance :

text
http://localhost:8000/metrics

Métriques disponibles

L'application expose actuellement les métriques personnalisées suivantes :

Métrique	Type	Description
dataprophet_predictions_total	Counter	Nombre total de prédictions générées
dataprophet_prediction_duration_seconds	Histogram	Temps nécessaire à la génération des prédictions
dataprophet_prediction_errors_total	Counter	Nombre total d'erreurs de prédiction

Les prédictions sont également classées selon quatre périodes :

before_2000
2000_2010
2010_2020
after_2020
Configuration de Prometheus

Prometheus utilise la configuration suivante :

yaml
global:
  scrape_interval: 5s
  evaluation_interval: 5s

scrape_configs:
  - job_name: "dataprophet-api"
    metrics_path: "/metrics"
    static_configs:
      - targets: ["api:8000"]


Prometheus collecte les métriques de l'API via le réseau interne Docker.

Accès à Prometheus

Interface Web Prometheus :

text
http://localhost:9090


La cible de l'API doit apparaître sous le nom :

text
dataprophet-api


Une cible fonctionnelle affiche le statut :

text
UP

Exemples de requêtes PromQL

Nombre total de prédictions :

promql
dataprophet_predictions_total


Nombre de prédictions par minute :

promql
sum(rate(dataprophet_predictions_total[5m])) * 60


Durée moyenne des prédictions :

promql
rate(dataprophet_prediction_duration_seconds_sum[5m])
/
rate(dataprophet_prediction_duration_seconds_count[5m])


Nombre total d'erreurs de prédiction :

promql
dataprophet_prediction_errors_total


20. Visualisation des métriques avec Grafana

DataProphet intègre Grafana pour visualiser les métriques applicatives collectées par Prometheus.

Grafana fournit des dashboards permettant de surveiller l'activité de l'API et les performances des prédictions du modèle.

Configuration de Grafana

Grafana est configuré via Docker Compose avec un stockage persistant et des fichiers de provisioning.

Le projet comprend :

text
grafana/
├── dashboards/
│   └── dataprophet-monitoring.json
└── provisioning/
    ├── dashboards/
    │   └── dashboard.yml
    └── datasources/
        └── prometheus.yml


Prometheus est configuré comme source de données de Grafana.

Accès à Grafana

Interface Web Grafana :

text
http://localhost:3000

Dashboard

Le dashboard DataProphet Monitoring fournit une vue d'ensemble des éléments suivants :

Nombre total de prédictions générées.
Activité des prédictions au fil du temps.
Répartition des prédictions par période de plantation.
Durée d'exécution des prédictions.
Erreurs de prédiction.

Le dashboard utilise des requêtes PromQL pour récupérer les métriques depuis Prometheus.

Cette architecture de monitoring permet de suivre le comportement de l'API et l'activité des prédictions.


21. Collecte des retours utilisateurs

DataProphet intègre un mécanisme de collecte des retours utilisateurs permettant de soumettre l'année de plantation prédite ainsi que la valeur réelle, lorsqu'elle est disponible.

L'endpoint dédié est :

text
POST /api/helpdata

Schéma des données

L'API utilise Pydantic pour valider les données reçues.

Champ	Type	Description
predicted_value	float	Année de plantation prédite
actual_value	float ou null	Année réelle fournie par l'utilisateur
comment	string ou null	Commentaire facultatif

Règles de validation :

predicted_value doit être supérieur à zéro.
actual_value doit être supérieur à zéro lorsqu'il est renseigné.
Les commentaires vides sont convertis en null.
Les champs supplémentaires sont rejetés.
Stockage des retours utilisateurs

Chaque soumission génère un identifiant unique.

Les retours sont enregistrés individuellement dans des fichiers JSON dans le répertoire :

text
data/feedback/


Chaque document JSON contient :

Un identifiant unique (feedback_id).
Un horodatage UTC (timestamp).
La valeur prédite (predicted_value).
La valeur réelle (actual_value).
Le commentaire de l'utilisateur (comment).

Exemple :

json
{
    "feedback_id": "feedback_example",
    "timestamp": "2026-12-22T16:41:37.578637+00:00",
    "predicted_value": 1998.5,
    "actual_value": 1999.0,
    "comment": "Prediction was very accurate."
}


Le répertoire feedback est monté comme volume Docker de type bind mount, ce qui permet de conserver les fichiers sur la machine hôte.

Ce mécanisme constitue une première étape vers l'analyse de la qualité des prédictions et l'amélioration future du modèle.

22. Tests automatisés et validation

DataProphet utilise Pytest et FastAPI TestClient pour vérifier le bon fonctionnement de l'API.

La suite de tests automatisés couvre les éléments suivants :

Test	Description
Health endpoint	Vérifie la disponibilité de l'API
Valid prediction	Vérifie la génération d'une prédiction
Missing required field	Vérifie la validation des champs obligatoires
Invalid latitude	Rejette les coordonnées géographiques invalides
Unknown category	Vérifie la gestion des catégories inconnues
Metrics endpoint	Vérifie la disponibilité des métriques Prometheus
Feedback endpoint	Vérifie la soumission des retours utilisateurs
Exécution des tests

Activer l'environnement virtuel :

bash
source .venv/bin/activate


Exécuter l'ensemble des tests :

bash
python -m pytest tests/ -v

Derniers résultats de validation
text
7 passed, 1 warning


Les sept tests automatisés ont été exécutés avec succès.

L'avertissement concerne un alias de compatibilité AnyIO déprécié dans la dépendance Starlette installée. Il n'empêche pas la réussite des tests.

Les tests automatisés permettent de vérifier le fonctionnement des endpoints, la validation des données, l'intégration du monitoring et la collecte des retours utilisateurs.