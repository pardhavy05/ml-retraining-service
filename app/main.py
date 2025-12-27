from fastapi import FastAPI
from app.tasks import monitor_and_retrain

app = FastAPI()


@app.get("/")
def home():
    return {"message": "Automated ML Retraining Service"}


@app.post("/check-performance")
def check_performance():
    task = monitor_and_retrain.delay()
    return {"task_id": task.id, "status": "Monitoring started"}
