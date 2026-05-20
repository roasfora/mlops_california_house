"""FastAPI prediction service.

Start with:
    uvicorn api.main:app --reload
or via Docker Compose.
"""
import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import src.config as cfg
from src.predict import load_production_model, predict as _predict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading production model on startup…")
    load_production_model()
    yield
    logger.info("API shutting down.")


app = FastAPI(
    title="California Housing Price Predictor",
    description="Predicts median house value (×$100 k) for a California census district.",
    version="1.0.0",
    lifespan=lifespan,
)


class HouseFeatures(BaseModel):
    MedInc:     float = Field(..., example=8.3252,    description="Median income (×$10 k)")
    HouseAge:   float = Field(..., example=41.0,      description="Median house age in years")
    AveRooms:   float = Field(..., example=6.984,     description="Average rooms per household")
    AveBedrms:  float = Field(..., example=1.024,     description="Average bedrooms per household")
    Population: float = Field(..., example=322.0,     description="Block-group population")
    AveOccup:   float = Field(..., example=2.556,     description="Average occupants per household")
    Latitude:   float = Field(..., example=37.88,     description="Latitude")
    Longitude:  float = Field(..., example=-122.23,   description="Longitude")


class PredictionResponse(BaseModel):
    predicted_value: float
    unit: str = "hundreds_of_thousands_USD"


@app.get("/health", tags=["ops"])
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict_price(features: HouseFeatures):
    try:
        value = _predict(features.model_dump())
        return PredictionResponse(predicted_value=round(value, 4))
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host=cfg._cfg["api"]["host"],
        port=cfg._cfg["api"]["port"],
        reload=True,
    )
