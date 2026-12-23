
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).with_name(
    "food-delivery-model.joblib"
)


class Features(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )

    Distance_km: float = Field(gt=0)
    Preparation_Time_min: float = Field(ge=0)

    Weather: Literal[
        "Clear", "Cloudy", "Rainy", "Foggy", "Windy"
    ]

    Traffic_Level: Literal[
        "Low", "Medium", "High"
    ]


class Prediction(BaseModel):
    predicted_delivery_time: float = Field(ge=0)
    unit: Literal["minutes"] = "minutes"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(
    title="Food Delivery Time Estimator API",
    version="1.0.0",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        os.getenv("FRONTEND_ORIGIN", "*")
    ],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(features: Features) -> Prediction:

    try:
        frame = pd.DataFrame([
            features.model_dump()
        ])

        model = app.state.model

        score = float(model.predict(frame)[0])

        return Prediction(
            predicted_delivery_time=round(max(0, score), 2)
        )

    except Exception:
        log.exception("Food delivery prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction unavailable"
        )
