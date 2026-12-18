
import pandas as pd
import numpy as np

from src.preprocessing import prepare_features, split_data


def test_prepare_features():
    df = pd.DataFrame({
        "Survived": [0, 1, 0, 1],
        "PassengerId": [1, 2, 3, 4],
        "Pclass": [3, 1, 2, 1],
        "Name": ["A", "B", "C", "D"],
        "Sex": ["male", "female", "male", "female"],
        "Age": [22, 38, np.nan, 35],
        "SibSp": [1, 1, 0, 1],
        "Parch": [0, 0, 0, 0],
        "Ticket": ["A", "B", "C", "D"],
        "Fare": [7.25, 71.28, 8.05, 53.1],
        "Cabin": [None, "C85", None, "C123"],
        "Embarked": ["S", "C", "S", "S"]
    })

    X, y = prepare_features(df)

    assert "Survived" not in X.columns
    assert len(X) == 4
    assert len(y) == 4
    assert y.tolist() == [0, 1, 0, 1]


def test_split_data():
    X = pd.DataFrame({"feature": range(100)})
    y = pd.Series([0, 1] * 50)

    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=0.2, random_state=42
    )

    assert len(X_train) == 80
    assert len(X_test) == 20
    assert len(y_train) == 80
    assert len(y_test) == 20
