from celery import Celery

celery_app = Celery("ml_tasks")

celery_app.conf.broker_url = "pyamqp://guest@localhost//"
celery_app.conf.result_backend = "rpc://"

# Auto-discover tasks
celery_app.autodiscover_tasks(["app"])
