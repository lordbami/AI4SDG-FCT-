# Work roadmap

## 0. Governance and data readiness

- [ ] Confirm imagery, annotation, and redistribution permissions; document provenance and licence.
- [ ] Keep raw large files in approved storage; record checksums and versioned download/access instructions.
- [ ] Review consent and policy requirements, especially for any camera-derived layer.
- [ ] Confirm the work is for aggregated planning support only, not individual identification, eviction targeting, or enforcement.

## 1. Dataset audit

- [ ] Inspect COCO JSON structure, image dimensions, categories, polygon/RLE validity, and nodata regions using streaming tools.
- [ ] Check for duplicate images, invalid references, empty annotations, edge-clipped buildings, and annotation anomalies.
- [ ] Create spatially separated train/validation/test splits to reduce geographic leakage.
- [ ] Add one permitted JPG/PNG sample under `dataset/` and a small, permitted label sample if needed for tests.
- [ ] Record class balance, instance counts, and known limitations.

## 2. Baseline model

- [ ] Select an instance-segmentation architecture compatible with the dataset and available compute.
- [ ] Train and evaluate building masks with documented metrics (for example mask AP/IoU), including performance by settlement/context and image quality where appropriate.
- [ ] Review false positives/negatives and uncertainty with local domain partners; do not present outputs as verified settlement boundaries.
- [ ] Keep checkpoints and full imagery outside ordinary Git unless an approved artifact-storage workflow is established.

## 3. ONNX packaging

- [ ] Export the selected model to `models/building_segmentation.onnx` with opset 12 or lower.
- [ ] Ensure outputs satisfy `docs/model-contract.md`, or update the contract and runner together.
- [ ] Validate ONNX Runtime CPU execution and compare outputs against the original model.
- [ ] Record model provenance, metrics, intended use, limitations, and checksum.

## 4. Inference package

- [ ] Run `python inference.py dataset/<sample>.png --output predictions.json` in a clean Python 3.11 environment.
- [ ] Run `python -m pytest` and a Docker smoke test.
- [ ] Confirm prediction masks map back accurately to original image coordinates.
- [ ] Confirm sample assets are permitted and evaluation-set data is absent.

## 5. Planning workflow (separate from model scoring)

- [ ] Aggregate verified building footprints into settlement morphology and density indicators.
- [ ] Combine with approved road, junction, walking, shade, water/sanitation, and population data only where provenance and use are appropriate.
- [ ] Treat access deficits and corridor candidates as hypotheses; validate them with residents, informal workers, NURTW, park managers, and relevant public agencies.
- [ ] Publish only aggregated findings that avoid exposing households or enabling harmful targeting.
