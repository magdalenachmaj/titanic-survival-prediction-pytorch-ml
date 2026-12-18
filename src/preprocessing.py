
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def create_preprocessor():
    """
    Create a preprocessing pipeline for the Titanic dataset.

    Numerical features:
    - Age
    - SibSp
    - Parch
    - Fare

    Categorical features:
    - Pclass
    - Sex
    - Embarked
    """

    numerical_features = ["Age", "SibSp", "Parch", "Fare"]
    categorical_features = ["Pclass", "Sex", "Embarked"]

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    return preprocessor


def prepare_features(df: pd.DataFrame):
    """
    Separate features and target variable.
    Remove columns that will not be used in the baseline model.
    """

    X = df.drop(
        columns=["Survived", "PassengerId", "Name", "Ticket", "Cabin"]
    )

    y = df["Survived"]

    return X, y



from sklearn.model_selection import train_test_split


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets.
    Stratification preserves the target class proportions.
    """

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )


def fit_preprocessor(preprocessor, X_train, X_test):
    """
    Fit preprocessing pipeline on training data
    and transform both training and testing data.
    """

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    return X_train_processed, X_test_processed
