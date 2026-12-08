import numpy as np

from inference import encode_coco_rle, mask_bbox, postprocess


def test_coco_rle_round_trip_run_lengths_cover_mask():
    mask = np.array([[0, 1, 1], [0, 0, 1]], dtype=bool)
    rle = encode_coco_rle(mask)
    assert rle["size"] == [2, 3]
    assert sum(rle["counts"]) == mask.size
    assert rle["counts"][0] == 2  # first two pixels in column-major order are background


def test_mask_bbox_and_empty_mask():
    mask = np.zeros((5, 6), dtype=bool)
    assert mask_bbox(mask) is None
    mask[1:4, 2:5] = True
    assert mask_bbox(mask) == [2, 1, 3, 3]


def test_postprocess_filters_low_score_and_returns_original_dimensions():
    masks = np.ones((1, 2, 4, 4), dtype=np.float32)
    scores = np.array([[0.9, 0.1]], dtype=np.float32)
    result = postprocess(masks, scores, (8, 6), 0.5, 0.5)
    assert len(result) == 1
    assert result[0]["bbox"] == [0, 0, 8, 6]
    assert result[0]["segmentation"]["size"] == [6, 8]
