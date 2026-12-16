
import pytest

from train import load_data, train_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

@pytest.fixture
def dataset():
    return load_data()

@pytest.fixture
def trained_model(dataset):
    X, y = dataset

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)

    return model, X_test, y_test, predictions

def test_data_has_5_features_and_10000_rows(dataset):
    X, y = dataset
    assert X.shape == (10000, 5)
    assert len(y) == 10000

def test_no_missing_values(dataset):
    X, y = dataset
    assert X.isnull().sum().sum() == 0
    assert y.isnull().sum() == 0

def test_predictions_length_and_values(trained_model):
    model, X_test, y_test, predictions = trained_model
    assert len(predictions) == len(X_test)
    assert set(predictions).issubset({0, 1})

def test_f1_score_at_least_070(trained_model):
    model, X_test, y_test, predictions = trained_model
    assert f1_score(y_test, predictions) >= 0.70
