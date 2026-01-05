from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

# Numerical features based on UCI Cleveland dataset
num_features = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak"
]

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features)
    ],
    remainder="passthrough"
)
