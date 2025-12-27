import os
import joblib
import numpy as np
from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

MODEL_PATH = "model/model.pkl"
DATA_PATH = "model/test_data.pkl"


def retrain_model():
    print("Retraining model...")

    X, y = load_wine(return_X_y=True)

    # Add feature noise (KEY CHANGE)
    noise = np.random.normal(0, 0.5, X.shape)
    X = X + noise

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4
    )

    model = DecisionTreeClassifier(max_depth=2)
    model.fit(X_train, y_train)

    os.makedirs("model", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump((X_test, y_test), DATA_PATH)

    print("Model retrained and saved")
