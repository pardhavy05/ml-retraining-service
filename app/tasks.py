from app.celery_app import celery_app
from app.monitor import get_model_accuracy, THRESHOLD
from app.retrain import retrain_model


@celery_app.task(name="app.tasks.monitor_and_retrain")
def monitor_and_retrain():
    accuracy = get_model_accuracy()
    print(f"Current Accuracy: {accuracy}")

    if accuracy < THRESHOLD:
        print("Accuracy below threshold. Retraining model...")
        retrain_model()
        return "Model retrained"
    else:
        print("Model performance is good")
        return "No retraining needed"
