import os
import joblib
from sklearn.metrics import accuracy_score
from app.retrain import retrain_model

MODEL_PATH = "model/model.pkl"
DATA_PATH = "model/test_data.pkl"

THRESHOLD = 0.85


def get_model_accuracy():
    # If test data does not exist, retrain first
    if not os.path.exists(DATA_PATH):
        print("Test data not found. Retraining model first...")
        retrain_model()

    model = joblib.load(MODEL_PATH)
    X_test, y_test = joblib.load(DATA_PATH)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return round(accuracy, 2)
