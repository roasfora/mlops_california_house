# California Housing — Local MLOps Pipeline

Notebook-to-production transformation of a regression project using
**MLflow** (experiment tracking + model registry) and **Apache Airflow** (orchestration),
all running locally — no cloud required.

---

## Project layout

```
.
├── dags/                  # Airflow DAG definition
│   └── train_pipeline.py
├── src/                   # Core business logic (importable modules)
│   ├── config.py          # Central config — reads config.yaml
│   ├── data.py            # Load & split data
│   ├── evaluate.py        # RMSE / MAE / R² computation
│   ├── train.py           # Train + MLflow logging
│   ├── promote.py         # Promote best model to Production stage
│   └── predict.py         # Load model & run inference
├── api/
│   └── main.py            # FastAPI prediction service
├── tests/
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_train.py
│   └── test_predict.py
├── data/
│   ├── raw/               # california_housing.csv (auto-generated)
│   └── processed/         # train.csv / test.csv   (auto-generated)
├── models/
├── mlruns/                # MLflow local tracking store
├── artifacts/             # metrics.json and other logged artifacts
├── logs/                  # Airflow task logs
├── config.yaml            # ← change hyperparameters here
├── run_pipeline.py        # One-shot runner (no Airflow needed)
├── Dockerfile             # API image
├── Dockerfile.mlflow      # MLflow server image
└── docker-compose.yml
```

---

## Quick Start — Local (no Docker)

### 1. Create and activate a virtual environment

```bash
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> Airflow is **not** in `requirements.txt` because it pulls a large dependency
> tree. Install it separately only if you want to use the DAG:
> ```bash
> pip install "apache-airflow==2.9.0" --constraint \
>   "https://raw.githubusercontent.com/apache/airflow/constraints-2.9.0/constraints-3.11.txt"
> ```

### 3. Run the pipeline (train → evaluate → promote)

```bash
python run_pipeline.py
```

This will:
- Download the California Housing dataset
- Split it into train / test sets
- Train a `RandomForestRegressor` wrapped in a `sklearn.Pipeline`
- Log params, metrics and artefacts to MLflow
- Register the model and promote it to the **Production** stage

### 4. Open the MLflow UI

```bash
mlflow ui --backend-store-uri mlruns --port 5000
```

Browse to **http://localhost:5000** to inspect runs, compare metrics
and navigate the model registry.

### 5. Start the prediction API

```bash
# from the project root so Python can find src/
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive docs: **http://localhost:8000/docs**

### 6. Make a test prediction with curl

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "MedInc":     8.3252,
    "HouseAge":   41.0,
    "AveRooms":   6.984,
    "AveBedrms":  1.024,
    "Population": 322.0,
    "AveOccup":   2.556,
    "Latitude":   37.88,
    "Longitude": -122.23
  }'
```

Expected response:

```json
{
  "predicted_value": 4.1523,
  "unit": "hundreds_of_thousands_USD"
}
```

---

## Run the tests

```bash
# Run all tests (training runs once per session via conftest.py fixtures)
pytest tests/ -v

# Run only fast data tests (no training needed)
pytest tests/test_data.py -v
```

---

## Apache Airflow (local, no Docker)

```bash
# Initialise Airflow (first time only)
export AIRFLOW_HOME=$(pwd)/airflow_home
export PYTHONPATH=$(pwd)
airflow db migrate
airflow users create --username admin --password admin \
  --firstname Admin --lastname User --role Admin --email admin@example.com

# Terminal 1 — webserver
airflow webserver --port 8080

# Terminal 2 — scheduler
airflow scheduler
```

Open **http://localhost:8080** (admin / admin), enable the
`california_housing_train_pipeline` DAG and trigger it manually with the
▶ button, or wait for its weekly schedule.

---

## Docker Compose — all services at once

```bash
# Build images and start everything
docker compose up --build

# First run: wait for airflow-init to finish before webserver becomes healthy
# Check progress with:
docker compose logs -f airflow-init
```

| Service          | URL                          | Credentials   |
|------------------|------------------------------|---------------|
| Airflow UI       | http://localhost:8080        | admin / admin |
| MLflow UI        | http://localhost:5000        | —             |
| Prediction API   | http://localhost:8000/docs   | —             |

After all services are healthy, trigger the pipeline:

```bash
# via Airflow CLI inside the container
docker compose exec airflow-webserver \
  airflow dags trigger california_housing_train_pipeline
```

Or click the ▶ button in the Airflow UI.

---

## Changing hyperparameters

Edit `config.yaml` — no code changes needed:

```yaml
model:
  params:
    n_estimators: 200   # increase trees
    max_depth: 8
```

Each run is tracked in MLflow with its own parameters, so you can compare
experiments side-by-side in the UI.

---

## How the model promotion works

`src/promote.py` scans **all registered versions**, picks the one with the
lowest RMSE, and calls `transition_model_version_stage(..., stage="Production")`.
Any previously promoted version is automatically archived.

The prediction API (`src/predict.py`) loads `models:/<name>/Production` on
startup. If nothing is promoted yet it falls back to the latest version —
useful during development.

---

## Evolving to a real production environment

| Concern             | Local (now)               | Next step                                              |
|---------------------|---------------------------|--------------------------------------------------------|
| Data storage        | `data/raw/*.csv`          | S3 bucket / Delta Lake                                 |
| Artifact storage    | `artifacts/`              | `mlflow server --default-artifact-root s3://…`        |
| Model registry      | Local file store          | MLflow on RDS + S3, or SageMaker Model Registry        |
| Orchestration       | Airflow (local)           | MWAA (managed Airflow on AWS) or Prefect Cloud         |
| API hosting         | `uvicorn` local           | SageMaker Endpoint / ECS Fargate / Lambda              |
| Container registry  | Local Docker build        | ECR (push with `docker push <account>.dkr.ecr…`)      |
| CI/CD               | `pytest` locally          | GitHub Actions: lint → test → build → push image       |
| Monitoring          | MLflow metrics page       | Evidently AI for drift, CloudWatch for latency         |

**Minimal migration path to AWS:**

```bash
# 1. Point MLflow to S3
export MLFLOW_TRACKING_URI=http://your-mlflow-server
export MLFLOW_S3_ENDPOINT_URL=...          # or leave unset for real S3

# 2. Deploy the API image to ECS
docker build -t housing-api .
docker tag housing-api <ecr-uri>:latest
docker push <ecr-uri>:latest
# Then create an ECS task definition pointing to that image.

# 3. Replace run_pipeline.py with a SageMaker Training Job
# sagemaker.sklearn.SKLearn(...).fit(inputs={"train": s3_uri})
```

The `src/` modules are **cloud-agnostic** — only `config.py` and environment
variables need to change when you migrate.
