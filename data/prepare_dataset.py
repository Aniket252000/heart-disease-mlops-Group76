import pandas as pd

# Column names from heart-disease.names
columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

# Load processed Cleveland dataset
df = pd.read_csv(
    "data/raw/processed.cleveland.data",
    header=None,
    names=columns
)

# Replace missing value symbol
df.replace("?", pd.NA, inplace=True)

# Convert all columns to numeric
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Convert target to binary
df["target"] = (df["num"] > 0).astype(int)

# Drop original target column
df.drop(columns=["num"], inplace=True)

# Drop rows with missing values
df.dropna(inplace=True)

# Save clean dataset
df.to_csv("data/heart.csv", index=False)

print("Dataset created successfully")
print("Shape:", df.shape)
