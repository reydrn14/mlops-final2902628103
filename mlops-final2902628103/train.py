
import json
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

FEATURES = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min"
]

CONFIG = {'n_estimators': 50, 'max_depth': 10, 'random_state': 42}

def load_data():
    df = pd.read_csv("data/ai4i2020.csv")

    df = df.rename(columns={
        "Air temperature [K]": "air_temp_k",
        "Process temperature [K]": "process_temp_k",
        "Rotational speed [rpm]": "rotational_speed_rpm",
        "Torque [Nm]": "torque_nm",
        "Tool wear [min]": "tool_wear_min"
    })

    X = df[FEATURES]
    y = df["Machine failure"]

    return X, y

def train_model(X_train, y_train):
    model = RandomForestClassifier(**CONFIG)
    model.fit(X_train, y_train)
    return model

if __name__ == "__main__":
    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1_score": float(f1_score(y_test, predictions))
    }

    joblib.dump(model, "model.joblib")

    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("Training completed!")
    print(metrics)
