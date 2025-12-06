"""
AI Detector API - Hybrid Ensemble System for AI-Generated Text Detection.

This module provides the FastAPI application and endpoints for detecting
AI-generated text using a combination of statistical, neural, and stylometric analysis.
"""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.ensemble import EnsembleDetector
from app.preprocessing import normalize_text

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

detector: EnsembleDetector | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup the ensemble detector on app startup/shutdown."""
    global detector
    logger.info("Initializing Ensemble Detector...")
    detector = EnsembleDetector()
    logger.info("Loading models...")
    detector.statistical.load_models()
    detector.neural.load_model()
    logger.info("Models loaded successfully.")
    yield


app = FastAPI(
    title="AI Detector API",
    description="Hybrid ensemble system for detecting AI-generated text",
    version="1.0.0",
    lifespan=lifespan,
)


class DetectionRequest(BaseModel):
    """Request model for text detection."""
    text: str


class DetectionResponse(BaseModel):
    """Response model containing detection results."""
    final_score: float
    verdict: str
    details: dict


@app.post("/detect", response_model=DetectionResponse)
async def detect_text(request: DetectionRequest) -> DetectionResponse:
    """
    Analyze text to determine if it was AI-generated.

    Args:
        request: DetectionRequest containing the text to analyze.

    Returns:
        DetectionResponse with final score, verdict, and detailed metrics.

    Raises:
        HTTPException: 400 if text is empty, 500 on detection failure.
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    try:
        clean_text = normalize_text(request.text)
        result = detector.predict(clean_text)
        return result
    except Exception as e:
        logger.error(f"Detection failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root() -> dict:
    """Health check endpoint."""
    return {"message": "AI Detector API is running. Use POST /detect to analyze text."}

