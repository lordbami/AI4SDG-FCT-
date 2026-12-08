"""Run building-instance segmentation with the repository's ONNX model.

Model contract: see docs/model-contract.md. This starter inference runner does not
ship a trained model or sample imagery; add both before running it end-to-end.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "building_segmentation.onnx"


def preprocess(image_path: Path, size: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Load RGB image, resize to model dimensions, and return float32 NCHW input."""
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        original_size = (image.width, image.height)
        resized = image.resize((size, size), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = np.transpose(array, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(tensor, dtype=np.float32), original_size


def encode_coco_rle(mask: np.ndarray) -> dict[str, Any]:
    """Encode a 2-D boolean mask as COCO uncompressed RLE (column-major order)."""
    flat = np.asarray(mask, dtype=np.uint8).reshape(-1, order="F")
    counts: list[int] = []
    current = 0
    run_length = 0
    for pixel in flat:
        value = int(pixel != 0)
        if value == current:
            run_length += 1
        else:
            counts.append(run_length)
            run_length = 1
            current = value
    counts.append(run_length)
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


def mask_bbox(mask: np.ndarray) -> list[int] | None:
    """Return COCO-style [x, y, width, height], or None for an empty mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return [x0, y0, x1 - x0 + 1, y1 - y0 + 1]


def postprocess(
    masks: np.ndarray,
    scores: np.ndarray,
    original_size: tuple[int, int],
    score_threshold: float,
    mask_threshold: float,
) -> list[dict[str, Any]]:
    """Filter model instances, resize masks, and encode results as COCO-style RLE."""
    masks = np.asarray(masks)
    scores = np.asarray(scores).reshape(-1)
    if masks.ndim == 4 and masks.shape[0] == 1:
        masks = masks[0]
    if masks.ndim != 3:
        raise ValueError(f"Expected masks shaped [N,H,W] or [1,N,H,W], got {masks.shape}")
    if masks.shape[0] != scores.size:
        raise ValueError(f"Model returned {masks.shape[0]} masks but {scores.size} scores")

    width, height = original_size
    results: list[dict[str, Any]] = []
    for mask_values, score in zip(masks, scores):
        score = float(score)
        if not np.isfinite(score) or score < score_threshold:
            continue
        binary = (mask_values >= mask_threshold).astype(np.uint8)
        image_mask = Image.fromarray(binary * 255).resize(
            (width, height), Image.Resampling.NEAREST
        )
        binary = np.asarray(image_mask, dtype=np.uint8) > 0
        bbox = mask_bbox(binary)
        if bbox is None:
            continue
        results.append(
            {
                "category_id": 1,
                "score": score,
                "bbox": bbox,
                "area": int(binary.sum()),
                "segmentation": encode_coco_rle(binary),
            }
        )
    return results


def run_inference(
    image_path: Path,
    model_path: Path = DEFAULT_MODEL,
    size: int = 512,
    score_threshold: float = 0.5,
    mask_threshold: float = 0.5,
) -> dict[str, Any]:
    """Execute ONNX inference and return a serializable prediction document."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"ONNX model not found: {model_path}. Train/export it per docs/model-contract.md."
        )
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("Install runtime dependencies with: pip install -r requirements.txt") from exc

    tensor, original_size = preprocess(image_path, size)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_names = {item.name for item in session.get_outputs()}
    if not {"masks", "scores"}.issubset(output_names):
        raise ValueError(
            "ONNX model must expose outputs named 'masks' and 'scores'; "
            f"found {sorted(output_names)}"
        )
    masks, scores = session.run(["masks", "scores"], {input_name: tensor})
    predictions = postprocess(masks, scores, original_size, score_threshold, mask_threshold)
    return {
        "image": image_path.name,
        "image_size": {"width": original_size[0], "height": original_size[1]},
        "category_id": 1,
        "category_name": "building",
        "predictions": predictions,
        "notice": "Predictions are unverified planning-support outputs, not site-level findings.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Input JPG or PNG image")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="ONNX model path")
    parser.add_argument("--output", type=Path, default=Path("predictions.json"))
    parser.add_argument("--size", type=int, default=512, help="Square model input size")
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    args = parser.parse_args()

    result = run_inference(
        args.image, args.model, args.size, args.score_threshold, args.mask_threshold
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {len(result['predictions'])} instance predictions to {args.output}")


if __name__ == "__main__":
    main()
