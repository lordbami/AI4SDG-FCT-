# ONNX model contract

The starter `inference.py` defines a simple, explicit contract so training/export work can proceed independently of the runner.

## Input

- One input tensor, float32, shape `[1, 3, 512, 512]` (NCHW).
- RGB channels, pixel values normalized to `[0, 1]`.
- Input name is read from the ONNX graph, so it may be chosen by the exporter.
- The current starter preprocesses by resizing the full image to a square. If letterboxing or tiling is needed for acceptable accuracy, update preprocessing and inverse geometry together and test it.

## Outputs

The graph must provide outputs with these exact names:

- `masks`: probabilities shaped `[1, N, H, W]` or `[N, H, W]`, where each plane represents one candidate building instance. Values are in `[0, 1]`.
- `scores`: confidence values shaped `[1, N]` or `[N]`, aligned with the mask planes.

The runner thresholds scores and masks, resizes masks back to the original image size, and writes category ID `1` (`building`), bbox, area, score, and COCO-style uncompressed RLE. Empty masks are discarded. Any model export with a different signature must be accompanied by a deliberate, tested change to `inference.py`.

## Export and validation gates

- Export with ONNX opset **12 or lower** (strictly below 13).
- Validate that ONNX Runtime CPU can load the model and run a batch of one.
- Compare pre-export and ONNX outputs on fixed validation images; document tolerances and metrics.
- Test small, large, clipped-at-edge, empty, and overlapping-building cases.
- Document data provenance, split strategy, class mapping, model version, and limitations; do not use organiser evaluation data for training or tuning.
