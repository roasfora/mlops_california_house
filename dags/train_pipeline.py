"""Airflow DAG — weekly train → evaluate → promote pipeline."""
import logging
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

# In Docker the project root is mounted at /opt/airflow/project.
# Locally you should have PYTHONPATH pointing to the project root.
sys.path.insert(0, "/opt/airflow/project")

logger = logging.getLogger(__name__)

DEFAULT_ARGS = {
    "owner": "mlops",
    "depends_on_past": False,
    "start_date": datetime(2024, 1, 1),
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}


# ── Task callables ─────────────────────────────────────────────────────────────

def _load_data(**context):
    from src.data import load_raw_data, split_data
    df = load_raw_data()
    split_data(df)
    logger.info("Data loaded and split.")


def _train(**context):
    from src.train import train
    run_id = train()
    # Pass run_id downstream via XCom
    context["ti"].xcom_push(key="run_id", value=run_id)
    logger.info("Training finished. run_id=%s", run_id)


def _promote(**context):
    from src.promote import promote_best_model
    promote_best_model(metric="rmse")
    logger.info("Best model promoted to Production.")


# ── DAG definition ─────────────────────────────────────────────────────────────

with DAG(
    dag_id="california_housing_train_pipeline",
    default_args=DEFAULT_ARGS,
    description="Train, evaluate and promote the California Housing model",
    schedule_interval="@weekly",
    catchup=False,
    tags=["mlops", "regression"],
) as dag:

    load_data = PythonOperator(
        task_id="load_data",
        python_callable=_load_data,
    )

    train_model = PythonOperator(
        task_id="train_model",
        python_callable=_train,
    )

    promote_model = PythonOperator(
        task_id="promote_model",
        python_callable=_promote,
    )

    load_data >> train_model >> promote_model
