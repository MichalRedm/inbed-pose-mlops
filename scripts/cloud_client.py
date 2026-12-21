"""HTTP client for querying cloud-deployed In-Bed Pose Estimation endpoints (VM & Lambda)."""

import argparse
import base64
import io
import time
from pathlib import Path

import httpx
from PIL import Image

DEFAULT_SAMPLE_IMAGE = "data/SLP/danaLab/00001/IR/uncover/image_000001.png"


def load_image_as_base64(image_path: str | Path | None, synthetic: bool = False) -> str:
    """Loads an image from disk or generates a synthetic 256x256 grayscale frame."""
    if not synthetic and image_path is not None and Path(image_path).exists():
        return base64.b64encode(Path(image_path).read_bytes()).decode("ascii")

    img = Image.new("L", (256, 256), color=96)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def parse_args() -> argparse.Namespace:
    """Parses CLI arguments for the cloud inference client."""
    parser = argparse.ArgumentParser(
        description="Send an inference request to an EC2 FastAPI or AWS Lambda endpoint."
    )
    parser.add_argument(
        "--url",
        type=str,
        required=True,
        help="Full POST endpoint URL (e.g. http://<IP>:8000/predict or Lambda Function URL).",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=DEFAULT_SAMPLE_IMAGE,
        help="Path to input image (falls back to synthetic image if missing).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force using a synthetic 256x256 grayscale test image.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Request timeout in seconds (default 60s for Lambda cold starts).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    img_b64 = load_image_as_base64(args.image, synthetic=args.synthetic)

    with httpx.Client(timeout=args.timeout) as client:
        t0 = time.perf_counter()
        response = client.post(args.url, json={"images_b64": [img_b64]})
        client_ms = (time.perf_counter() - t0) * 1000.0
        response.raise_for_status()
        preds = response.json()

    result = preds[0]
    print("=" * 65)
    print("Cloud In-Bed Pose Estimation — Client Response")
    print("=" * 65)
    print(f"Endpoint URL         : {args.url}")
    print(f"HTTP Status          : {response.status_code}")
    print(f"Client Latency (RTT) : {client_ms:.2f} ms")
    print(f"Server Inference     : {result['inference_time_ms']:.2f} ms")
    print(f"Device               : {result['device']}")
    print(f"Batch Size Processed : {result['batch_size_processed']}")
    print("-" * 65)
    print(f"{'Joint':<14} | {'X (px)':>8} | {'Y (px)':>8} | {'Confidence':>10}")
    print("-" * 65)
    for kp in result["keypoints"]:
        print(
            f"{kp['name']:<14} | {kp['x']:8.2f} | {kp['y']:8.2f} | {kp['confidence']:10.4f}"
        )
    print("=" * 65)


if __name__ == "__main__":
    main()
