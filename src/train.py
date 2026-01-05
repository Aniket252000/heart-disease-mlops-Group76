import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

# Import preprocessing pipeline
from src.preprocess import preprocessor

# Load the prepared dataset
# The dataset is generated from processed.cleveland.data and cleaned using prepare_dataset.py
df = pd.read_csv("data/heart.csv")

# Separate features and target
X = df.drop("target", axis=1)
y = df["target"]

# Define models to evaluate

models = {
    # Baseline linear model
    "LogisticRegression": LogisticRegression(max_iter=1000),

    # Tree-based ensemble model
    "RandomForest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# Train, evaluate, and log each model
for model_name, model in models.items():

    # Start a new MLflow experiment run
    with mlflow.start_run(run_name=model_name):

        # Create a pipeline combining preprocessing and model
        pipeline = Pipeline([
            ("preprocess", preprocessor),
            ("model", model)
        ])

        # Perform 5-fold cross-validation using ROC-AUC
        scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=5,
            scoring="roc_auc"
        )

        # Log evaluation metric to MLflow
        mlflow.log_metric("roc_auc", scores.mean())

        # Train the model on the full dataset
        pipeline.fit(X, y)

        # Log the trained model as an MLflow artifact
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model"
        )

        # Print result to console for quick verification
        print(f"{model_name} ROC-AUC: {scores.mean():.4f}")
