FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir \
    scikit-learn pandas numpy "mlflow>=2.11.0" \
    "fastapi>=0.110.0" "uvicorn[standard]>=0.27.0" pydantic pyyaml

COPY . .

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
