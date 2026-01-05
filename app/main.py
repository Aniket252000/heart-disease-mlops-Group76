from fastapi import FastAPI
import pandas as pd
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("file:/app/mlruns")

# Create FastAPI app
app = FastAPI(
    title="Heart Disease Prediction API",
    description="Predicts the risk of heart disease using a trained ML model",
    version="1.0"
)

# Load the trained MLflow model
# Logistic Regression model from MLflow UI
MODEL_PATH = "mlruns/0/models/m-58338f3ed7dc4c17a7b375b9f2d31c8c/artifacts"
model = mlflow.sklearn.load_model(MODEL_PATH)


# Prediction endpoint
@app.post("/predict")
def predict(data: dict):
    """
    Accepts patient data as JSON
    Returns prediction and confidence score
    """

    # Convert JSON input to pandas DataFrame
    df = pd.DataFrame([data])

    # Generate prediction
    prediction = model.predict(df)[0]
    confidence = model.predict_proba(df)[0].max()

    return {
        "prediction": int(prediction),
        "confidence": float(confidence)
    }
