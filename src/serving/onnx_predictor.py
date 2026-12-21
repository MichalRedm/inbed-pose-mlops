"""Lightweight NumPy/ONNX Runtime inference engine (no PyTorch or BentoML imports)."""

import base64
import io
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from src.serving.schemas import KeypointPrediction, PosePredictionResponse

LSP_JOINT_NAMES: list[str] = [
    "R_Ankle",
    "R_Knee",
    "R_Hip",
    "L_Hip",
    "L_Knee",
    "L_Ankle",
    "R_Wrist",
    "R_Elbow",
    "R_Shoulder",
    "L_Shoulder",
    "L_Elbow",
    "L_Wrist",
    "Thorax",
    "Head",
]


def decode_heatmaps_numpy(
    heatmaps: np.ndarray, image_size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Decodes (B, J, H, W) heatmaps via argmax into (B, J, 2) coords and (B, J) confs."""
    batch_size, num_joints, hm_h, hm_w = heatmaps.shape
    flat = heatmaps.reshape(batch_size, num_joints, -1)
    max_indices = np.argmax(flat, axis=-1)
    confs = np.max(flat, axis=-1)

    y_hm = max_indices // hm_w
    x_hm = max_indices % hm_w

    scale_x = float(image_size[1]) / float(hm_w)
    scale_y = float(image_size[0]) / float(hm_h)

    x_img = x_hm.astype(np.float32) * scale_x
    y_img = y_hm.astype(np.float32) * scale_y

    coords = np.stack([x_img, y_img], axis=-1)
    return coords, confs.astype(np.float32)


class ONNXPoseInferenceEngine:
    """Encapsulates ONNX Runtime session loading, preprocessing, and inference."""

    def __init__(
        self,
        model_path: str | Path,
        in_channels: int = 1,
        num_joints: int = 14,
        image_size: tuple[int, int] = (256, 256),
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        self.in_channels = in_channels
        self.num_joints = num_joints
        self.image_size = image_size
        self.device = "cpu"

        self.session = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self._warmup()

    def _warmup(self) -> None:
        """Runs a single dummy inference pass to warm up ONNX Runtime kernels."""
        dummy = np.zeros(
            (1, self.in_channels, self.image_size[0], self.image_size[1]),
            dtype=np.float32,
        )
        self.session.run([self.output_name], {self.input_name: dummy})

    def preprocess_base64_images(self, images_b64: list[str]) -> np.ndarray:
        """Decodes base64 images into a (B, C, H, W) float32 NumPy array."""
        if not images_b64:
            raise ValueError("images_b64 must contain at least one image.")

        h_target, w_target = self.image_size
        arrays: list[np.ndarray] = []

        for b64_str in images_b64:
            raw_bytes = base64.b64decode(b64_str)
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img_conv = (
                    img.convert("L") if self.in_channels == 1 else img.convert("RGB")
                )
                img_resized = img_conv.resize(
                    (w_target, h_target), Image.Resampling.BILINEAR
                )
                arr = np.asarray(img_resized, dtype=np.float32) / 255.0
                if arr.ndim == 2:
                    arr = np.expand_dims(arr, axis=0)  # (1, H, W)
                else:
                    arr = np.transpose(arr, (2, 0, 1))  # (C, H, W)
                arrays.append(arr)

        return np.stack(arrays, axis=0).astype(np.float32)

    def predict_batch(self, images_b64: list[str]) -> list[PosePredictionResponse]:
        """Runs ONNX inference and returns one PosePredictionResponse per image."""
        t_start = time.perf_counter()
        batch = self.preprocess_base64_images(images_b64)
        batch_size = int(batch.shape[0])

        outputs = self.session.run([self.output_name], {self.input_name: batch})
        heatmaps = np.asarray(outputs[0], dtype=np.float32)
        coords, confs = decode_heatmaps_numpy(heatmaps, image_size=self.image_size)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        responses: list[PosePredictionResponse] = []
        for idx in range(batch_size):
            keypoints = [
                KeypointPrediction(
                    name=LSP_JOINT_NAMES[j],
                    x=round(float(coords[idx, j, 0]), 2),
                    y=round(float(coords[idx, j, 1]), 2),
                    confidence=round(float(confs[idx, j]), 4),
                )
                for j in range(self.num_joints)
            ]
            responses.append(
                PosePredictionResponse(
                    keypoints=keypoints,
                    coordinates=[
                        [
                            round(float(coords[idx, j, 0]), 2),
                            round(float(coords[idx, j, 1]), 2),
                        ]
                        for j in range(self.num_joints)
                    ],
                    confidences=[
                        round(float(confs[idx, j]), 4) for j in range(self.num_joints)
                    ],
                    batch_size_processed=batch_size,
                    inference_time_ms=round(elapsed_ms, 3),
                    device=self.device,
                )
            )
        return responses
