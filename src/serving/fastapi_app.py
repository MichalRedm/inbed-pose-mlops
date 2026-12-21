"""Lightweight FastAPI server for EC2 / VM ONNX pose estimation deployment."""

import logging
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.serving.onnx_predictor import ONNXPoseInferenceEngine
from src.serving.schemas import PosePredictionResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("inbed_pose_vm")

MODEL_PATH = os.environ.get("MODEL_PATH", "artifacts/model.onnx")

app = FastAPI(
    title="In-Bed Pose Estimation API (ONNX / VM)",
    version="1.0.0",
)

_engine: ONNXPoseInferenceEngine | None = None


def get_engine() -> ONNXPoseInferenceEngine:
    """Lazily initializes and caches the global ONNX inference engine."""
    global _engine
    if _engine is None:
        logger.info("Loading ONNX model from %s", MODEL_PATH)
        _engine = ONNXPoseInferenceEngine(model_path=MODEL_PATH)
        logger.info("ONNX model loaded and warmed up on device=%s", _engine.device)
    return _engine


class PredictRequest(BaseModel):
    """JSON request schema containing base64-encoded images."""

    images_b64: list[str] = Field(
        ..., min_length=1, description="List of base64-encoded input images."
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness and model configuration health check."""
    return {"status": "ok", "model_path": MODEL_PATH, "device": "cpu"}


@app.post("/predict", response_model=list[PosePredictionResponse])
def predict(request: PredictRequest) -> list[PosePredictionResponse]:
    """Runs pose estimation on a batch of base64-encoded images."""
    try:
        engine = get_engine()
        responses = engine.predict_batch(request.images_b64)
        logger.info(
            "PREDICT batch_size=%d inference_time_ms=%.3f device=%s",
            len(request.images_b64),
            responses[0].inference_time_ms,
            responses[0].device,
        )
        return responses
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
