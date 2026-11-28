import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


def prepare_data(df):

    print("\n" + "=" * 40)
    print("DATA PREPROCESSING")
    print("=" * 40)

    # Separate input features and target
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    # 80% training and 20% testing
    # Stratify keeps the churn percentage similar
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Identify numerical and categorical columns
    numeric_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns

    categorical_columns = X.select_dtypes(
        include=["object", "str"]
    ).columns

    print("\nNumerical Columns:")
    print(numeric_columns.tolist())

    print("\nCategorical Columns:")
    print(categorical_columns.tolist())

    # Numerical preprocessing
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ])

    # Combine both preprocessing pipelines
    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            numeric_columns
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_columns
        )
    ])

    print("\nTraining Data:", X_train.shape)
    print("Testing Data:", X_test.shape)

    print("\nTraining Churn Percentage:")
    print(y_train.value_counts(normalize=True) * 100)

    print("\nTesting Churn Percentage:")
    print(y_test.value_counts(normalize=True) * 100)

    return X_train, X_test, y_train, y_test, preprocessor