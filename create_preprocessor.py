
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer

# Load original dataset
df = pd.read_csv("df_neo.csv")

# Recreate the same downsampling used during ANN preparation
df_false = df[df["hazardous"] == False]
df_true = df[df["hazardous"] == True]

np.random.seed(42)

false_indices = np.random.choice(
    df_false.index,
    size=45000,
    replace=False
)

df_false_sampled = df_false.loc[false_indices]

df_downsampled = pd.concat(
    [df_false_sampled, df_true]
)

df_downsampled = df_downsampled.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Separate features and target
X = df_downsampled.drop(
    columns=["hazardous", "id", "name"]
)

y = df_downsampled["hazardous"]

# Recreate the original train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Recreate the original preprocessing
transformer = ColumnTransformer(
    transformers=[
        ("t1", StandardScaler(), [0, 1, 2, 3, 6]),
        ("t2", OrdinalEncoder(), [4, 5])
    ]
)

transformer.fit(X_train)

# Save preprocessing object and original feature names
joblib.dump(
    {
        "transformer": transformer,
        "columns": list(X_train.columns)
    },
    "ann_preprocessor.pkl"
)

print("Preprocessor saved successfully!")
print("Original columns:", list(X_train.columns))
