# Unit tests for Heart Disease MLOps project


import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.preprocess import preprocessor


def test_dataset_loads():
    """
    Test if the prepared dataset loads correctly
    and contains the target column.
    """
    df = pd.read_csv("data/heart.csv")
    assert not df.empty
    assert "target" in df.columns


def test_preprocessing_pipeline():
    df = pd.read_csv("data/heart.csv")
    X = df.drop("target", axis=1)

    X_transformed = preprocessor.fit_transform(X)

    assert X_transformed is not None
    assert X_transformed.shape[0] == X.shape[0]


def test_model_prediction():
    """
    Test if a simple model can be trained and make predictions
    using the preprocessing pipeline.
    """
    df = pd.read_csv("data/heart.csv")
    X = df.drop("target", axis=1)
    y = df["target"]

    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", LogisticRegression(max_iter=1000))
    ])

    pipeline.fit(X, y)
    preds = pipeline.predict(X)

    assert len(preds) == len(y)
