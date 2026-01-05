Heart Disease Prediction – End-to-End MLOps Pipeline

This repository contains an end-to-end MLOps pipeline for predicting the risk of heart disease using patient health data.
The project demonstrates how a machine learning model can be developed, tracked, tested, containerized, and deployed using modern MLOps best practices.


Problem Statement
-----------------
The objective of this project is to build a machine learning classifier that predicts
the presence or absence of heart disease based on patient medical attributes, and
deploy it as a production-ready, monitored API.


Dataset
-------
Dataset Name: Heart Disease UCI Dataset (Cleveland)
Source: UCI Machine Learning Repository
File Used: processed.cleveland.data

Target Variable:
0 -> No heart disease
1 -> Presence of heart disease

The raw dataset is stored under data/raw/ and is programmatically cleaned and converted
into a structured CSV file (heart.csv) to ensure reproducibility.


Exploratory Data Analysis (EDA)
-------------------------------
Exploratory Data Analysis was performed to:
- Understand feature distributions
- Analyze class imbalance
- Study correlations between features and target variable

Visualizations such as histograms, count plots, and correlation heatmaps are included
in the EDA notebook.


Model Development
-----------------
Two machine learning models were trained and evaluated:
1. Logistic Regression (selected final model)
2. Random Forest (baseline comparison)

Evaluation Strategy:
- 5-fold Cross Validation
- Metric: ROC-AUC

The Logistic Regression model achieved the best ROC-AUC score and was selected
for deployment.


Experiment Tracking
-------------------
MLflow was used to track:
- Model parameters
- Evaluation metrics
- Trained model artifacts

This enables reproducibility and easy comparison between multiple model runs.


Technology Stack
----------------
Programming Language: Python
Data Processing: Pandas, NumPy
Machine Learning: Scikit-learn
Experiment Tracking: MLflow
API Framework: FastAPI
Testing: PyTest
Containerization: Docker
Orchestration: Kubernetes (Minikube)
Version Control: Git & GitHub


Running the Project Locally
---------------------------

Step 1: Create Virtual Environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

Step 2: Train Model
python -m src.train

Step 3: Start API
uvicorn app.main:app --reload

Open browser:
http://localhost:8000/docs


Docker Deployment
-----------------
docker build -t heart-disease-api .
docker run -p 8000:8000 heart-disease-api

Swagger UI:
http://localhost:8000/docs


Kubernetes Deployment (Minikube)
--------------------------------
minikube start
eval $(minikube docker-env)
docker build -t heart-disease-api .
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
minikube service heart-disease-service


Testing
-------
Unit tests are implemented using PyTest to validate:
- Dataset loading
- Preprocessing pipeline
- Model inference

Run tests using:
pytest tests/


Results and Screenshots
-----------------------
Screenshots demonstrating:
- MLflow experiment tracking
- FastAPI predictions
- Dockerized API
- PyTest execution
- Kubernetes deployment

are available in the screenshots/ directory.


Author
------
Group 76:
Name                                       BITS ID

Aniket Wani                              2024aa05690
Jitendra Kumar Chaudhary                 2024aa05875
Suvam Pattnaik                           2024aa05851
Akram Sadiq vali Pamadi                  2024aa05054
Samujjwal singh Chauhan                  2024aa05271
