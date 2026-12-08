# AI4SDG-FCT-

Starter repository for **star.vision × Team Alugoke — AI4SDG Smart City Abuja, Nigeria**. The project aims to develop an evidence-led, people-centred workflow for mapping building footprints and settlement morphology from high-resolution imagery, then supporting field-verified planning priorities.

> **Current status: project scaffold only.** No trained ONNX model, real sample imagery, or site-level findings are included yet. Those must be added after data permissions, model training, export, and validation are in place.

## Project principles

- Support **upgrading, not clearance**; planning support only.
- Do not identify individuals or create individual profiles.
- Do not use model outputs for eviction, enforcement, or automated decisions about residents.
- Treat detected clusters, access gaps, and potential corridors as hypotheses requiring community consultation and field verification.
- Collect or use camera-derived data only with appropriate policy approval and community consent.
- Report model limitations and uncertainty; do not claim site-level findings before validation.

## Repository outline

```text
.
├── README.md
├── inference.py                  # ONNX Runtime inference CLI (starter)
├── requirements.txt              # Python runtime dependencies
├── Dockerfile                    # Reproducible CPU runtime
├── .gitignore
├── dataset/
│   ├── README.md                 # Data instructions and sample-image TODO
│   └── .gitkeep
├── models/
│   ├── README.md                 # ONNX artifact instructions
│   └── .gitkeep
├── docs/
│   ├── model-contract.md         # Input/output contract for ONNX export
│   └── roadmap.md                # Work plan and acceptance checklist
└── tests/
    └── test_inference.py         # Starter postprocessing tests
```

## Intended deliverable

The eventual submission package should contain:

1. `models/building_segmentation.onnx` — trained building-instance segmentation model exported with **ONNX opset 12 or lower** (below 13).
2. `inference.py` — preprocessing, ONNX Runtime inference, and postprocessing. It loads the model from the repository-relative path above by default.
3. `dataset/` — at least one permitted, valid JPG or PNG sample; include labels only if the script or tests use them.
4. Runtime environment definition (`requirements.txt` and `Dockerfile` are provided as a starting point).

The scaffold is not yet a complete submission: the ONNX artifact and valid sample image still need to be supplied. The organiser's evaluation set should remain separate and must not be committed.

## Quick start (after adding the model and a sample image)

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
python inference.py dataset/sample.png --output predictions.json
```

Run the starter tests with `python -m pytest`.

## Input and output contract

The starter runner expects an RGB image and an ONNX model with one float32 input shaped `[1, 3, 512, 512]` (NCHW, RGB values in `[0, 1]`). The model must expose outputs named `masks` and `scores`; see [`docs/model-contract.md`](docs/model-contract.md) before training/exporting. Output predictions are written as JSON with COCO-style uncompressed RLE masks.

## Data and large files

Do not commit the 65 GB source JSON or the full imagery archive to ordinary Git. Keep restricted/raw data in approved storage, document checksums and access instructions, and use small licensed sample assets for this repository. Consider Git LFS or an external artifact store for model weights when appropriate; ensure the final evaluation environment can retrieve the artifact.

## Roadmap

See [`docs/roadmap.md`](docs/roadmap.md) for milestones from data access and validation through ONNX export and reproducible inference.
