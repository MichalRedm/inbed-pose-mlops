"""AWS Lambda handler for ONNX In-Bed Pose Estimation (Part B)."""

import base64
import json
import logging
import os
from typing import Any

from src.serving.onnx_predictor import ONNXPoseInferenceEngine

logger = logging.getLogger("inbed_pose_lambda")
logger.setLevel(logging.INFO)

MODEL_PATH = os.environ.get("MODEL_PATH", "/var/task/artifacts/model.onnx")

# Load the model outside the handler so it persists across warm invocations.
_ENGINE: ONNXPoseInferenceEngine | None = None
if os.path.exists(MODEL_PATH):
    logger.info("Cold start: loading ONNX model from %s", MODEL_PATH)
    _ENGINE = ONNXPoseInferenceEngine(model_path=MODEL_PATH)
    logger.info("Cold start complete: ONNX model ready on device=%s", _ENGINE.device)


def _get_engine() -> ONNXPoseInferenceEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = ONNXPoseInferenceEngine(model_path=MODEL_PATH)
    return _ENGINE


def _parse_payload(event: dict[str, Any]) -> dict[str, Any]:
    """Extracts JSON payload from either a Function URL event or direct invoke."""
    if "body" in event and event["body"] is not None:
        raw_body = event["body"]
        if isinstance(raw_body, str):
            if event.get("isBase64Encoded"):
                raw_body = base64.b64decode(raw_body).decode("utf-8")
            parsed = json.loads(raw_body)
            if isinstance(parsed, dict):
                return parsed
            raise ValueError("JSON request body must be an object.")
        if isinstance(raw_body, dict):
            return raw_body
    return event


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """AWS Lambda entrypoint supporting Function URL and direct JSON invocation."""
    try:
        payload = _parse_payload(event)
        images_b64 = payload.get("images_b64")
        if not isinstance(images_b64, list) or not images_b64:
            return {
                "statusCode": 400,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps(
                    {"error": "Request must include a non-empty 'images_b64' list."}
                ),
            }

        engine = _get_engine()
        predictions = engine.predict_batch(images_b64)
        logger.info(
            "PREDICT batch_size=%d inference_time_ms=%.3f device=%s",
            len(images_b64),
            predictions[0].inference_time_ms,
            predictions[0].device,
        )
        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps([p.model_dump() for p in predictions]),
        }
    except (json.JSONDecodeError, ValueError) as exc:
        logger.warning("Bad request: %s", exc)
        return {
            "statusCode": 400,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": str(exc)}),
        }
    except Exception as exc:
        logger.exception("Lambda inference error")
        return {
            "statusCode": 500,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": str(exc)}),
        }
