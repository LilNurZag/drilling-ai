from __future__ import annotations

from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from data_models import LithologyType, RiskType, GISMethod
from ml_model import GISRecommender


app = FastAPI(title="Tatneft GIS Optimizer API")


class IntervalRequest(BaseModel):
    top_md: float
    bottom_md: float
    lithology: List[LithologyType]
    risks: List[RiskType]
    is_productive: bool


class RecommendationResponse(BaseModel):
    method: GISMethod
    confidence: float


_recommender: GISRecommender | None = None


def get_recommender() -> GISRecommender:
    global _recommender
    if _recommender is None:
        try:
            _recommender = GISRecommender.load("models/recommender.joblib")
        except Exception:
            _recommender = GISRecommender()
    return _recommender


@app.post("/recommend", response_model=List[RecommendationResponse])
async def get_recommendations(interval: IntervalRequest):
    try:
        features = {
            "top_md": interval.top_md,
            "bottom_md": interval.bottom_md,
            "lithology": interval.lithology,
            "risks": interval.risks,
            "is_productive": interval.is_productive,
        }
        recommender = get_recommender()
        recs = recommender.recommend(features)
        return [RecommendationResponse(method=m, confidence=float(c)) for m, c in recs]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    return {"message": "Tatneft GIS Optimization API"}

