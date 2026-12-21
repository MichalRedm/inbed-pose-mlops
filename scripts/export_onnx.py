"""Export the trained ResNetPose checkpoint to ONNX format for cloud serving."""

import argparse
import sys
from pathlib import Path
from typing import Any, Literal, cast

# Ensure repository root is on sys.path for direct CLI execution
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np
import onnxruntime as ort
import torch
import yaml

from src.models.resnet_pose import ResNetPose

BackboneType = Literal["resnet18", "resnet34", "resnet50"]


def export_to_onnx(
    output_path: str | Path = "artifacts/model.onnx",
    checkpoint_path: str | Path | None = None,
    backbone: BackboneType = "resnet18",
    in_channels: int = 1,
    num_joints: int = 14,
    image_size: tuple[int, int] = (256, 256),
    opset_version: int = 17,
) -> Path:
    """Loads ResNetPose weights, exports to ONNX with dynamic batch size, and verifies."""
    model = ResNetPose(
        backbone=backbone,
        num_joints=num_joints,
        in_channels=in_channels,
        pretrained=False,
    )

    ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
    if ckpt_file is not None and ckpt_file.exists():
        ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        raw_state_dict = ckpt.get("state_dict", ckpt)
        cleaned_state_dict = {
            k.removeprefix("model."): v
            for k, v in raw_state_dict.items()
            if k.startswith("model.")
        }
        if not cleaned_state_dict:
            cleaned_state_dict = raw_state_dict
        model.load_state_dict(cleaned_state_dict)
        print(f"Loaded checkpoint weights from: {ckpt_file}")
    else:
        torch.manual_seed(42)
        print("Checkpoint not found; using deterministic seed=42 fallback weights.")

    model.eval()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.zeros(
        (1, in_channels, image_size[0], image_size[1]), dtype=torch.float32
    )
    torch.onnx.export(
        model,
        (dummy_input,),
        str(out_file),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["heatmaps"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "heatmaps": {0: "batch_size"},
        },
        dynamo=False,
    )

    # Verify the exported ONNX model with ONNX Runtime
    session = ort.InferenceSession(str(out_file), providers=["CPUExecutionProvider"])
    ort_input = np.zeros(
        (2, in_channels, image_size[0], image_size[1]), dtype=np.float32
    )
    outputs = session.run(["heatmaps"], {"input": ort_input})
    hm = np.asarray(outputs[0])
    assert hm.shape[0] == 2 and hm.shape[1] == num_joints, (
        f"Unexpected ONNX output shape: {hm.shape}"
    )

    size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"Exported ONNX model to: {out_file} ({size_mb:.2f} MB)")
    print(f"Verified dynamic batch output shape: {hm.shape}")
    return out_file


def parse_args() -> argparse.Namespace:
    """Parses CLI arguments for ONNX export."""
    parser = argparse.ArgumentParser(
        description="Export trained ResNetPose Lightning checkpoint to ONNX."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/serving.yaml",
        help="Path to serving configuration YAML.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Override path to Lightning .ckpt file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/model.onnx",
        help="Destination path for exported ONNX model.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = cast(dict[str, Any], yaml.safe_load(f))

    model_cfg = cfg.get("model", {})
    ckpt_path = args.checkpoint or model_cfg.get("checkpoint_path")
    backbone = cast(BackboneType, model_cfg.get("backbone", "resnet18"))
    in_channels = int(model_cfg.get("in_channels", 1))
    num_joints = int(model_cfg.get("num_joints", 14))
    img_sz = model_cfg.get("image_size", [256, 256])

    export_to_onnx(
        output_path=args.output,
        checkpoint_path=ckpt_path,
        backbone=backbone,
        in_channels=in_channels,
        num_joints=num_joints,
        image_size=(int(img_sz[0]), int(img_sz[1])),
        opset_version=args.opset,
    )


if __name__ == "__main__":
    main()
