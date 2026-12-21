"""Unit tests for ONNX cloud serving (Part A FastAPI VM & Part B AWS Lambda)."""

import base64
import importlib.util
import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.serving.onnx_predictor import ONNXPoseInferenceEngine

MODEL_PATH = Path("artifacts/model.onnx")


def _make_dummy_image_b64(size: tuple[int, int] = (256, 256)) -> str:
    img = Image.new("L", size, color=128)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _load_lambda_handler():
    handler_path = Path("deploy/lambda/handler.py").resolve()
    spec = importlib.util.spec_from_file_location("lambda_handler", handler_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="artifacts/model.onnx not found")
def test_onnx_inference_engine_predict_batch() -> None:
    """ONNXPoseInferenceEngine returns 14 keypoints per image for a batch."""
    engine = ONNXPoseInferenceEngine(model_path=MODEL_PATH)
    img_b64 = _make_dummy_image_b64()
    preds = engine.predict_batch([img_b64, img_b64])

    assert len(preds) == 2
    for pred in preds:
        assert len(pred.keypoints) == 14
        assert len(pred.coordinates) == 14
        assert len(pred.confidences) == 14
        assert pred.batch_size_processed == 2
        assert pred.device == "cpu"
        assert pred.inference_time_ms >= 0.0


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="artifacts/model.onnx not found")
def test_fastapi_vm_health_and_predict(monkeypatch: pytest.MonkeyPatch) -> None:
    """FastAPI VM app serves /health and /predict with valid responses."""
    from src.serving import fastapi_app

    monkeypatch.setattr(fastapi_app, "MODEL_PATH", str(MODEL_PATH))
    monkeypatch.setattr(fastapi_app, "_engine", None)

    client = TestClient(fastapi_app.app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    resp = client.post("/predict", json={"images_b64": [_make_dummy_image_b64()]})
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert len(data[0]["keypoints"]) == 14


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="artifacts/model.onnx not found")
def test_lambda_handler_function_url_and_direct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lambda handler works for Function URL events, direct JSON, and bad payloads."""
    monkeypatch.setenv("MODEL_PATH", str(MODEL_PATH))
    lambda_mod = _load_lambda_handler()
    img_b64 = _make_dummy_image_b64()

    # Direct invocation
    direct_resp = lambda_mod.handler({"images_b64": [img_b64]}, None)
    assert direct_resp["statusCode"] == 200
    direct_body = json.loads(direct_resp["body"])
    assert len(direct_body) == 1
    assert len(direct_body[0]["keypoints"]) == 14

    # Function URL HTTP v2 invocation
    url_event = {"body": json.dumps({"images_b64": [img_b64]})}
    url_resp = lambda_mod.handler(url_event, None)
    assert url_resp["statusCode"] == 200
    url_body = json.loads(url_resp["body"])
    assert len(url_body) == 1
    assert len(url_body[0]["keypoints"]) == 14

    # Missing images_b64 -> 400
    bad_resp = lambda_mod.handler({"body": json.dumps({})}, None)
    assert bad_resp["statusCode"] == 400
