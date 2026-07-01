import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# --------------------------
# Load Dataset
# --------------------------

df = pd.read_csv("dataset/employee_features.csv")

print("Dataset Shape:", df.shape)

# --------------------------
# Drop Unnecessary Columns
# --------------------------

drop_columns = [

    "EmployeeNumber",

    "EmployeeCount",

    "Over18",

    "StandardHours"

]

df.drop(columns=drop_columns, inplace=True)

# --------------------------
# Target Variable
# --------------------------

y = df["Attrition"]

X = df.drop("Attrition", axis=1)

# --------------------------
# Numerical Features
# --------------------------

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

# --------------------------
# Categorical Features
# --------------------------

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nNumerical Features")
print(numerical_features)

print("\nCategorical Features")
print(categorical_features)

# --------------------------
# Pipelines
# --------------------------

numeric_pipeline = Pipeline(

    steps=[

        ("scaler", StandardScaler())

    ]

)

categorical_pipeline = Pipeline(

    steps=[

        ("encoder",
         OneHotEncoder(handle_unknown="ignore"))

    ]

)

# --------------------------
# Combine
# --------------------------

preprocessor = ColumnTransformer(

    transformers=[

        ("num",
         numeric_pipeline,
         numerical_features),

        ("cat",
         categorical_pipeline,
         categorical_features)

    ]

)

# --------------------------
# Train Test Split
# --------------------------

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42,

    stratify=y

)

print("\nTraining Samples:", len(X_train))

print("Testing Samples:", len(X_test))

# --------------------------
# Fit Preprocessor
# --------------------------

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print("\nProcessed Train Shape")

print(X_train_processed.shape)

print("\nProcessed Test Shape")

print(X_test_processed.shape)

# --------------------------
# Save Objects
# --------------------------

joblib.dump(preprocessor, "models/preprocessor.pkl")

joblib.dump(X_train_processed, "models/X_train.pkl")

joblib.dump(X_test_processed, "models/X_test.pkl")

joblib.dump(y_train, "models/y_train.pkl")

joblib.dump(y_test, "models/y_test.pkl")

print("\nPreprocessing Completed Successfully!")